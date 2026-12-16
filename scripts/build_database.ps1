<#
.SYNOPSIS
    Builds normalized Arknights operator and base skill database files from raw game data.

.DESCRIPTION
    Reads data/raw/building_data_en.json and data/raw/character_table_en.json,
    merges every operator with all of their RIIC base skills (including unlock phase,
    slot index, upgrade tiers, room type, efficiency, and target formulas), and
    outputs full JSON/CSV databases plus a Trading Post & Factory subset.
#>

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$RawDir = Join-Path $ProjectRoot "data\raw"
$OutDir = Join-Path $ProjectRoot "data"

$BuildingDataPath = Join-Path $RawDir "building_data_en.json"
$CharTablePath = Join-Path $RawDir "character_table_en.json"

if (-not (Test-Path $BuildingDataPath)) {
    throw "Missing raw file: $BuildingDataPath"
}
if (-not (Test-Path $CharTablePath)) {
    throw "Missing raw file: $CharTablePath"
}

Add-Type -AssemblyName System.Web.Extensions
$Serializer = New-Object System.Web.Script.Serialization.JavaScriptSerializer
$Serializer.MaxJsonLength = [int]::MaxValue

Write-Host "Loading raw JSON tables..."
$BuildingData = $Serializer.DeserializeObject([System.IO.File]::ReadAllText($BuildingDataPath, [System.Text.Encoding]::UTF8))
$CharTable = $Serializer.DeserializeObject([System.IO.File]::ReadAllText($CharTablePath, [System.Text.Encoding]::UTF8))

$CharsMap = $BuildingData["chars"]
$BuffsMap = $BuildingData["buffs"]

function Convert-RarityToInt {
    param([string]$Rarity)
    switch ($Rarity) {
        "TIER_1" { return 1 }
        "TIER_2" { return 2 }
        "TIER_3" { return 3 }
        "TIER_4" { return 4 }
        "TIER_5" { return 5 }
        "TIER_6" { return 6 }
        default  { return 0 }
    }
}

function Convert-PhaseLabel {
    param([string]$Phase)
    switch ($Phase) {
        "PHASE_0" { return "E0" }
        "PHASE_1" { return "E1" }
        "PHASE_2" { return "E2" }
        default   { return $Phase }
    }
}

function Remove-RichTextTags {
    param([string]$Text)
    if ([string]::IsNullOrEmpty($Text)) { return "" }
    return [regex]::Replace($Text, "</?[@$]?[^>]*>", "")
}

function Write-Utf8NoBom {
    param(
        [string]$Path,
        [string]$Content
    )
    $Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($Path, $Content, $Utf8NoBom)
}

$Operators = New-Object System.Collections.Generic.List[object]
$SkillRows = New-Object System.Collections.Generic.List[object]
$TradingFactoryOperators = New-Object System.Collections.Generic.List[object]
$TradingFactorySkillRows = New-Object System.Collections.Generic.List[object]

$SortedCharIds = $CharsMap.Keys | Sort-Object {
    if ($CharTable.ContainsKey($_)) { $CharTable[$_]["name"] } else { $_ }
}

foreach ($CharId in $SortedCharIds) {
    $CharBase = $CharsMap[$CharId]
    $CharInfo = if ($CharTable.ContainsKey($CharId)) { $CharTable[$CharId] } else { $null }

    $Name = if ($CharInfo) { [string]$CharInfo["name"] } else { $CharId }
    $Appellation = if ($CharInfo) { [string]$CharInfo["appellation"] } else { "" }
    $RarityRaw = if ($CharInfo) { [string]$CharInfo["rarity"] } else { "" }
    $Rarity = Convert-RarityToInt $RarityRaw
    $Profession = if ($CharInfo) { [string]$CharInfo["profession"] } else { "" }
    $SubProfession = if ($CharInfo) { [string]$CharInfo["subProfessionId"] } else { "" }
    $NationId = if ($CharInfo -and $null -ne $CharInfo["nationId"]) { [string]$CharInfo["nationId"] } else { "" }
    $GroupId = if ($CharInfo -and $null -ne $CharInfo["groupId"]) { [string]$CharInfo["groupId"] } else { "" }
    $TeamId = if ($CharInfo -and $null -ne $CharInfo["teamId"]) { [string]$CharInfo["teamId"] } else { "" }
    $IsNotObtainable = if ($CharInfo) { [bool]$CharInfo["isNotObtainable"] } else { $false }
    $MaxManpower = [long]$CharBase["maxManpower"]

    $OperatorSkills = New-Object System.Collections.Generic.List[object]
    $RoomTypeSet = New-Object System.Collections.Generic.HashSet[string]
    $HasTrading = $false
    $HasFactory = $false
    $HasGold = $false
    $HasExp = $false

    $BuffSlots = $CharBase["buffChar"]
    for ($SlotIndex = 0; $SlotIndex -lt $BuffSlots.Count; $SlotIndex++) {
        $SlotObj = $BuffSlots[$SlotIndex]
        $BuffDataRaw = $SlotObj["buffData"]

        # Empty buff slots are represented as an empty dictionary in raw JSON
        if ($null -eq $BuffDataRaw -or ($BuffDataRaw -is [System.Collections.IDictionary])) {
            continue
        }

        $BuffTiers = @($BuffDataRaw)
        for ($TierIndex = 0; $TierIndex -lt $BuffTiers.Count; $TierIndex++) {
            $Tier = $BuffTiers[$TierIndex]
            $BuffId = [string]$Tier["buffId"]
            $BuffDef = $BuffsMap[$BuffId]
            if ($null -eq $BuffDef) {
                throw "Buff ID '$BuffId' on operator '$CharId' not found in building_data buffs."
            }

            $Cond = $Tier["cond"]
            $UnlockPhaseRaw = [string]$Cond["phase"]
            $UnlockPhase = Convert-PhaseLabel $UnlockPhaseRaw
            $UnlockLevel = [int]$Cond["level"]

            $RoomType = [string]$BuffDef["roomType"]
            $BuffCategory = [string]$BuffDef["buffCategory"]
            $BuffName = [string]$BuffDef["buffName"]
            $Efficiency = [double]$BuffDef["efficiency"]
            $RawDesc = [string]$BuffDef["description"]
            $CleanDesc = Remove-RichTextTags $RawDesc

            $TargetsList = @()
            if ($BuffDef["targets"] -is [System.Array] -or ($BuffDef["targets"] -is [System.Collections.IList])) {
                $TargetsList = @($BuffDef["targets"] | ForEach-Object { [string]$_ })
            }

            $IsFinalTier = ($TierIndex -eq ($BuffTiers.Count - 1))
            $ReplacesBuffId = if ($TierIndex -gt 0) { [string]$BuffTiers[$TierIndex - 1]["buffId"] } else { "" }

            [void]$RoomTypeSet.Add($RoomType)
            if ($RoomType -eq "TRADING") { $HasTrading = $true }
            if ($RoomType -eq "MANUFACTURE") {
                $HasFactory = $true
                if ($TargetsList -contains "F_GOLD") { $HasGold = $true }
                if ($TargetsList -contains "F_EXP") { $HasExp = $true }
            }

            $SkillEntry = [ordered]@{
                slot_index            = $SlotIndex
                tier_index            = $TierIndex
                is_final_tier_in_slot = $IsFinalTier
                replaces_buff_id      = $ReplacesBuffId
                buff_id               = $BuffId
                buff_name             = $BuffName
                room_type             = $RoomType
                buff_category         = $BuffCategory
                unlock_phase          = $UnlockPhase
                unlock_level          = $UnlockLevel
                base_efficiency       = $Efficiency
                targets               = $TargetsList
                description           = $CleanDesc
                raw_description       = $RawDesc
            }
            $OperatorSkills.Add($SkillEntry)

            $FlatRow = [ordered]@{
                char_id               = $CharId
                operator_name         = $Name
                rarity                = $Rarity
                profession            = $Profession
                slot_index            = $SlotIndex
                tier_index            = $TierIndex
                is_final_tier_in_slot = $IsFinalTier
                replaces_buff_id      = $ReplacesBuffId
                buff_id               = $BuffId
                buff_name             = $BuffName
                room_type             = $RoomType
                buff_category         = $BuffCategory
                unlock_phase          = $UnlockPhase
                unlock_level          = $UnlockLevel
                base_efficiency       = $Efficiency
                targets               = ($TargetsList -join "|")
                description           = $CleanDesc
            }
            $SkillRows.Add([PSCustomObject]$FlatRow)

            if ($RoomType -eq "TRADING" -or $RoomType -eq "MANUFACTURE") {
                $TradingFactorySkillRows.Add([PSCustomObject]$FlatRow)
            }
        }
    }

    $RoomTypesArr = [string[]]@()
    if ($RoomTypeSet.Count -gt 0) {
        $TmpRooms = New-Object System.Collections.Generic.List[string]
        foreach ($rt in $RoomTypeSet) { $TmpRooms.Add($rt) }
        $TmpRooms.Sort()
        $RoomTypesArr = $TmpRooms.ToArray()
    }
    $OpObj = [ordered]@{
        char_id            = $CharId
        name               = $Name
        appellation        = $Appellation
        rarity             = $Rarity
        profession         = $Profession
        sub_profession     = $SubProfession
        nation_id          = $NationId
        group_id           = $GroupId
        team_id            = $TeamId
        is_not_obtainable  = $IsNotObtainable
        max_morale         = ($MaxManpower / 360000.0)
        room_types         = $RoomTypesArr
        has_trading_skill  = $HasTrading
        has_factory_skill  = $HasFactory
        has_gold_skill     = $HasGold
        has_exp_skill      = $HasExp
        skill_count        = $OperatorSkills.Count
        base_skills        = $OperatorSkills.ToArray()
    }
    $Operators.Add($OpObj)

    if ($HasTrading -or $HasFactory) {
        $TfSkillList = New-Object System.Collections.Generic.List[object]
        foreach ($sk in $OperatorSkills) {
            if ($sk["room_type"] -eq "TRADING" -or $sk["room_type"] -eq "MANUFACTURE") {
                $TfSkillList.Add($sk)
            }
        }
        $TfOpObj = [ordered]@{
            char_id           = $CharId
            name              = $Name
            rarity            = $Rarity
            profession        = $Profession
            sub_profession    = $SubProfession
            nation_id         = $NationId
            group_id          = $GroupId
            team_id           = $TeamId
            has_trading_skill = $HasTrading
            has_factory_skill = $HasFactory
            has_gold_skill    = $HasGold
            has_exp_skill     = $HasExp
            relevant_skills   = $TfSkillList.ToArray()
        }
        $TradingFactoryOperators.Add($TfOpObj)
    }
}

# Build 1-row-per-operator CSV summary
$OperatorSummaryRows = foreach ($Op in $Operators) {
    $SkillSummaries = foreach ($Sk in $Op["base_skills"]) {
        "$($Sk['room_type']) [$($Sk['unlock_phase']) Lv$($Sk['unlock_level'])]: $($Sk['buff_name']) ($($Sk['description']))"
    }
    [PSCustomObject][ordered]@{
        char_id           = $Op["char_id"]
        name              = $Op["name"]
        rarity            = $Op["rarity"]
        profession        = $Op["profession"]
        sub_profession    = $Op["sub_profession"]
        nation_id         = $Op["nation_id"]
        group_id          = $Op["group_id"]
        team_id           = $Op["team_id"]
        room_types        = ($Op["room_types"] -join "|")
        has_trading_skill = $Op["has_trading_skill"]
        has_factory_skill = $Op["has_factory_skill"]
        has_gold_skill    = $Op["has_gold_skill"]
        has_exp_skill     = $Op["has_exp_skill"]
        skill_count       = $Op["skill_count"]
        skills_summary    = ($SkillSummaries -join " ; ")
    }
}

$Summary = [ordered]@{
    generated_at_utc                = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    source_server                   = "en"
    total_operators                 = $Operators.Count
    total_skill_tiers               = $SkillRows.Count
    operators_with_trading_skill    = @($Operators | Where-Object { $_["has_trading_skill"] }).Count
    operators_with_factory_skill    = @($Operators | Where-Object { $_["has_factory_skill"] }).Count
    operators_with_gold_skill       = @($Operators | Where-Object { $_["has_gold_skill"] }).Count
    operators_with_exp_skill        = @($Operators | Where-Object { $_["has_exp_skill"] }).Count
    operators_trading_or_factory    = $TradingFactoryOperators.Count
    trading_factory_skill_tiers     = $TradingFactorySkillRows.Count
}

Write-Host "Writing output files..."

Write-Utf8NoBom -Path (Join-Path $OutDir "operators_base_skills.json") -Content ($Operators | ConvertTo-Json -Depth 10)
Write-Utf8NoBom -Path (Join-Path $OutDir "trading_factory_skills.json") -Content ($TradingFactoryOperators | ConvertTo-Json -Depth 10)
Write-Utf8NoBom -Path (Join-Path $OutDir "database_summary.json") -Content ($Summary | ConvertTo-Json -Depth 5)

$OperatorSummaryRows | Export-Csv -Path (Join-Path $OutDir "operators.csv") -NoTypeInformation -Encoding UTF8
$SkillRows | Export-Csv -Path (Join-Path $OutDir "operator_base_skills.csv") -NoTypeInformation -Encoding UTF8
$TradingFactorySkillRows | Export-Csv -Path (Join-Path $OutDir "trading_factory_skills.csv") -NoTypeInformation -Encoding UTF8

Write-Host "Database build complete:"
$Summary | ConvertTo-Json -Depth 3
