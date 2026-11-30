# Gauntlet of Barbarossa against other engines with fastchess, for training data from the games
# (Barbarossa option -d: the search leaf of every move, joined with the PGN results by uci_data.py).
#
# Creates <Root>\<Name>\ with:
#   eng\        working directory of Barbarossa: one .data file per process (normal log off: -l 5)
#   eng2\       the same for the second Barbarossa version (-Config2 / -Barbarossa2), if given
#   games.pgn   the games (results for the join)
#   fastchess.log, command.txt (the full fastchess command), openings.txt (the opening range used)
# The openings are taken sequentially; <Root>\next-opening.txt remembers where the next run starts, so that
# runs do not repeat openings. Afterwards:
#   python uci_data.py --data <Root>\<Name>\eng --pgn <Root>\<Name>\games.pgn --engine Barbarossa
#       --out <data dir> --name <Name> --shards 4
# With a second version (-Config2 and / or -Barbarossa2) both versions play the opponents (not each other)
# with the same openings (fastchess gauntlet with 2 seeds), names -EngName and -EngName2 in the PGN; join
# each with its data folder and name (--data eng2 --engine <EngName2>).
# Time odds: -Tc2 gives the second version its own time control (e.g. twice the time of the first).
# Self play only: -SelfOnly, the two versions play each other (round robin, both colours of every opening),
# no opponents; both write data (eng, eng2), each joined with its own name.
#
# Example (MEMO):
#   .\run_uci_games.ps1 -Name ug-test1 -Games 100
#   .\run_uci_games.ps1 -Name ug-a -Games 4800 -Opponents Tantabus,Luna
#   .\run_uci_games.ps1 -Name ug-c -Games 4800 -Barbarossa <exe> -Config scale-c-lin.cfg -EngName clin
#       -Config2 scale-r4.cfg -EngName2 r4
#   .\run_uci_games.ps1 -Name sp-odds-a -Games 5000 -SelfOnly -Barbarossa <exe> -EngName r100a -EngName2 r100a-t2
#       -Tc 10+0.1 -Tc2 20+0.2 -Hash 16 -Concurrency 4
param(
    [Parameter(Mandatory = $true)][string]$Name,
    [Parameter(Mandatory = $true)][int]$Games,      # total games (all opponents), rounded up to whole pairs
    # Barbarossa scored 56-62% against ECE-X2, Admete, Odonata (ug-check), 46-60% against Tantabus, Luna,
    # Weiawaga (ug-cand1); ECE12 (15% for it in ug-test1) and CT800 (32%) are too weak
    [string[]]$Opponents = @("ECE-X2", "Admete", "Odonata", "Tantabus", "Luna", "Weiawaga"),
    [string]$Tc = "10+0.1",
    [string]$Tc2 = "",                              # time control of the second version (time odds); default -Tc
    [switch]$SelfOnly,                              # only the two versions against each other, no opponents
    [int]$Hash = 0,                                 # option.Hash of the Barbarossa versions in MB; 0 = not sent
    [int]$Concurrency = 6,
    [string]$Barbarossa = "C:\Engines\Barbarossa\Barbarossa-0.8.0-ucidat.exe",   # needs option -d
    [string]$Config = "",                           # config file for Barbarossa (-c), e.g. eval parameters
    [string]$EngName = "Barbarossa",                # name of Barbarossa in the PGN
    [string]$Barbarossa2 = "",                      # second version: executable (default: -Barbarossa)
    [string]$Config2 = "",                          # second version: config file
    [string]$EngName2 = "Barbarossa2",              # second version: name in the PGN
    [string]$EnginesDir = "C:\Engines",
    [string]$Openings = "C:\Learn\Tune\hvar\open\open-moves-uniq-fm1.fen",
    [int]$Start = 0,                                # first opening (1-based); 0 = from next-opening.txt
    [string]$Root = "C:\Learn\Tune\hvar\ugames",
    [string]$FastChess = "C:\Program Files (x86)\fastchess-windows-x86-64\fastchess.exe"
)

$ErrorActionPreference = "Stop"

$known = @{
    "ECE12"   = "ECE\ECE12.exe"
    "ECE-X2"  = "ECE\ECE-X2\ECE-X2.exe"
    "CT800"   = "ct800-v1.43\binaries\Windows\CT800_V1.43_x64.exe"
    "Admete"  = "Other\admete_1.5.0_windows_x86-64.exe"
    "Odonata" = "Other\odonata-0.5.1-windows-modern.exe"
    "Weiawaga" = "Other\Weiawaga-v4.0-x86_64-pc-windows-msvc.exe"
    "Tantabus" = "Other\tantabus-windows-2019-x86-64-v3.exe"
    "Luna"    = "Other\luna_2.0.0_avx2_win_x86-64.exe"
    "Zurichess" = "Zurichess\zurichess-glarus-windows-amd64.exe"
    "Zevra"   = "Zevra\bin\zevra_popcnt.exe"
    "GreKo"   = "greko-2021.12\bin\GreKo-Windows-64.exe"
    "Blocky"  = "Other\Blocky-2.0.0-x86.exe"
    "Supernova" = "Other\Supernova_2.4.exe"
}
# UCI options per engine (checked with "uci"; all search with 1 thread by default): 16 MB hash like
# Barbarossa (its minimum), threads 1 explicitly, own books off (games start from our openings)
$engineOptions = @{
    "ECE12"   = @()
    "ECE-X2"  = @("option.ECE-X2 Threads=1", "option.ECE-X2 Hash Size=16", "option.ECE-X2 Use Book=false")
    "CT800"   = @("option.Hash=16", "option.OwnBook=false")
    "Admete"  = @("option.Hash=16")
    "Odonata" = @("option.Threads=1", "option.Hash=16")
    "Weiawaga" = @("option.Threads=1", "option.Hash=16")
    "Tantabus" = @("option.Hash=16")
    "Luna"    = @("option.Hash=16")
    "Zurichess" = @("option.Hash=16")
    "Zevra"   = @("option.Hash=16")
    "GreKo"   = @("option.Threads=1", "option.Hash=16")
    "Blocky"  = @("option.Hash=128")	# its minimum
    "Supernova" = @("option.Threads=1", "option.Hash=16")
}

$dir = Join-Path $Root $Name
if (Test-Path $dir) { throw "$dir exists already: choose another name" }
foreach ($f in @($Barbarossa, $Openings, $FastChess)) {
    if (-not (Test-Path $f)) { throw "not found: $f" }
}

$two = [bool]($Barbarossa2 -or $Config2 -or $Tc2 -or $SelfOnly)
if ($SelfOnly) { $Opponents = @() }
if (-not $Tc2) { $Tc2 = $Tc }
$engineArgs = @()
foreach ($o in $Opponents) {
    if (-not $known.ContainsKey($o)) { throw "unknown opponent $o (known: $($known.Keys -join ', '))" }
    $exe = Join-Path $EnginesDir $known[$o]
    if (-not (Test-Path $exe)) { throw "not found: $exe" }
    $engineArgs += @("-engine", "cmd=$exe", "name=$o", "dir=$(Split-Path $exe)", "tc=$Tc") + $engineOptions[$o]
}

if ($two -and -not $Barbarossa2) { $Barbarossa2 = $Barbarossa }
if ($two -and $EngName2 -eq $EngName) { throw "the two versions need different names (-EngName, -EngName2)" }
$seeds = if ($two) { 2 } else { 1 }
# games per round: both colours of every version against every opponent, and the two versions against
# each other (fastchess plays the seeds of a gauntlet also against each other)
$perRound = 2 * ($Opponents.Count * $seeds + $seeds * ($seeds - 1) / 2)
if ($SelfOnly) { $perRound = 2 }
$rounds = [int][math]::Ceiling($Games / $perRound)
$nextFile = Join-Path $Root "next-opening.txt"
New-Item -ItemType Directory -Force $Root | Out-Null
if ($Start -le 0) {
    $Start = if (Test-Path $nextFile) { [int](Get-Content $nextFile) } else { 1 }
}
$used = $rounds                                     # gauntlet: one opening per round, for all opponents
Set-Content -Path $nextFile -Value ($Start + $used)

$eng = Join-Path $dir "eng"
New-Item -ItemType Directory -Force $eng | Out-Null
$pgn = Join-Path $dir "games.pgn"

function BarArgs([string]$cfg) {
    $a = "-l 5 -d"
    if ($cfg) {
        if (-not (Test-Path $cfg)) { throw "not found: $cfg" }
        $a += " -c $cfg"
    }
    return $a
}
$barHash = if ($Hash -gt 0) { @("option.Hash=$Hash") } else { @() }
$barEngines = @("-engine", "cmd=$Barbarossa", "name=$EngName", "args=$(BarArgs $Config)", "dir=$eng", "tc=$Tc") + $barHash
if ($two) {
    if (-not (Test-Path $Barbarossa2)) { throw "not found: $Barbarossa2" }
    $eng2 = Join-Path $dir "eng2"
    New-Item -ItemType Directory -Force $eng2 | Out-Null
    $barEngines += @("-engine", "cmd=$Barbarossa2", "name=$EngName2", "args=$(BarArgs $Config2)", "dir=$eng2", "tc=$Tc2") + $barHash
}
$tour = if ($SelfOnly) { @("-tournament", "roundrobin") } else { @("-tournament", "gauntlet", "-seeds", "$seeds") }
$fcArgs = $barEngines + $engineArgs + @("-each", "proto=uci") + $tour + @(
    "-rounds", "$rounds", "-games", "2", "-repeat",
    "-concurrency", "$Concurrency",
    "-openings", "file=$Openings", "format=epd", "order=sequential", "start=$Start",
    "-pgnout", "file=$pgn",
    "-log", "file=$(Join-Path $dir 'fastchess.log')", "level=warn",
    "-ratinginterval", "50",
    "-recover"
)

Set-Content -Path (Join-Path $dir "command.txt") -Value ("`"$FastChess`" " + ($fcArgs -join " "))
Set-Content -Path (Join-Path $dir "openings.txt") -Value "$Openings start $Start, $used openings"
Write-Host "$Name : $($rounds * $perRound) games ($rounds rounds x ${perRound}: $seeds version(s) x $($Opponents.Count) opponents x 2 colours, and the versions against each other), tc $Tc (second version $Tc2),"
Write-Host "  concurrency $Concurrency, openings from $Start, output $dir"

& $FastChess @fcArgs
