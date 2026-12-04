# Gauntlet of Barbarossa against other engines with fastchess, for training data from the games
# (Barbarossa option -d: the search leaf of every move, joined with the PGN results by uci_data.py).
#
# Creates <Root>\<Name>\ with:
#   eng\        working directory of Barbarossa: one .data file per process (normal log off: -l 5)
#   eng2\       the same for the second Barbarossa version (-Config2 / -Barbarossa2), if given
#   games.pgn   the games (results for the join)
#   fastchess.log, command.txt (the full fastchess command), openings.txt (the opening range used)
#   fastchess.out  everything fastchess and the engines print; the console shows only the rating table and
#                  warnings (some engines, e.g. MagicTree, flood the console); -ShowAll shows all of it
# Interim and final score of two versions from the PGN (also of several runs pooled): pgn_versions.ps1.
# The openings are taken sequentially; <Root>\next-opening.txt remembers where the next run starts, so that
# runs do not repeat openings. Afterwards:
#   python uci_data.py --data <Root>\<Name>\eng --pgn <Root>\<Name>\games.pgn --engine Barbarossa
#       --out <data dir> --name <Name> --shards 4
# With a second version (-Config2 and / or -Barbarossa2) both versions play the opponents (not each other)
# with the same openings (fastchess gauntlet with 2 seeds), names -EngName and -EngName2 in the PGN; join
# each with its data folder and name (--data eng2 --engine <EngName2>).
# Time odds: -TcBar gives Barbarossa its own time control against the opponents (-Tc), e.g. twice their time
# against much stronger engines; -Tc2 gives the second version its own (default -TcBar).
# Self play only: -SelfOnly, the two versions play each other (round robin, both colours of every opening),
# no opponents; both write data (eng, eng2), each joined with its own name.
# Opponents: names from the machine's engine file (-EnginesFile, default C:\Engines\engines.json; JSON, kept per
# machine in the user's private lab repository, engines\<machine>.json): per engine the path (relative to its
# enginesDir or absolute), the fastchess options (option.<UCI name>=<value>), notes, and "disabled" with a
# reason for engines not to play. A new engine needs only a new entry there, not a new script.
#
# Example (MEMO):
#   .\run_uci_games.ps1 -Name ug-test1 -Games 100
#   .\run_uci_games.ps1 -Name ug-a -Games 4800 -Opponents Tantabus,Weiawaga
#   .\run_uci_games.ps1 -Name ug-c -Games 4800 -Barbarossa <exe> -Config scale-c-lin.cfg -EngName clin
#       -Config2 scale-r4.cfg -EngName2 r4
#   .\run_uci_games.ps1 -Name sp-odds-a -Games 5000 -SelfOnly -Barbarossa <exe> -EngName r100a -EngName2 r100a-t2
#       -Tc 10+0.1 -Tc2 20+0.2 -Hash 16 -Concurrency 4
#   .\run_uci_games.ps1 -Name ug-cjec-a -Games 4000 -Opponents Cadence,Javelin,ECE-X2,CT800-146 -Barbarossa <exe>
#       -EngName r100b -Tc 10+0.1 -Hash 16 -Concurrency 4
#   .\run_uci_games.ps1 -Name ug-qd -Games 2000 -Opponents Qapla,Dumb -Barbarossa <exe> -EngName r100a -Tc 10+0.1
#       -TcBar 20+0.2 -Hash 16 -Concurrency 4
param(
    [Parameter(Mandatory = $true)][string]$Name,
    [Parameter(Mandatory = $true)][int]$Games,      # total games (all opponents), rounded up to whole pairs
    [string[]]$Opponents = @(),                     # names in the engine file (required unless -SelfOnly)
    [string]$Tc = "10+0.1",
    [string]$TcBar = "",                            # time control of Barbarossa (time odds); default -Tc
    [string]$Tc2 = "",                              # time control of the second version; default -TcBar
    [switch]$ShowAll,                               # console: all output, not only the rating table
    [switch]$SelfOnly,                              # only the two versions against each other, no opponents
    [int]$Hash = 0,                                 # option.Hash of the Barbarossa versions in MB; 0 = not sent
    [int]$Concurrency = 6,
    [string]$Barbarossa = "C:\Engines\Barbarossa\Barbarossa-0.8.0-ucidat.exe",   # needs option -d
    [string]$Config = "",                           # config file for Barbarossa (-c), e.g. eval parameters
    [string]$EngName = "Barbarossa",                # name of Barbarossa in the PGN
    [string]$Barbarossa2 = "",                      # second version: executable (default: -Barbarossa)
    [string]$Config2 = "",                          # second version: config file
    [string]$EngName2 = "Barbarossa2",              # second version: name in the PGN
    [string]$EnginesFile = "C:\Engines\engines.json",   # the machine's opponent engines
    [string]$Openings = "C:\Learn\Tune\hvar\open\open-moves-uniq-fm1.fen",
    [int]$Start = 0,                                # first opening (1-based); 0 = from next-opening.txt
    [string]$Root = "C:\Learn\Tune\hvar\ugames",
    [string]$FastChess = "C:\Program Files (x86)\fastchess-windows-x86-64\fastchess.exe"
)

$ErrorActionPreference = "Stop"

$dir = Join-Path $Root $Name
if (Test-Path $dir) { throw "$dir exists already: choose another name" }
foreach ($f in @($Barbarossa, $Openings, $FastChess)) {
    if (-not (Test-Path $f)) { throw "not found: $f" }
}

$two = [bool]($Barbarossa2 -or $Config2 -or $Tc2 -or $SelfOnly)
if ($SelfOnly) { $Opponents = @() }
if (-not $TcBar) { $TcBar = $Tc }
if (-not $Tc2) { $Tc2 = $TcBar }
$engineArgs = @()
if (-not $SelfOnly) {
    if ($Opponents.Count -eq 0) { throw "no opponents: give -Opponents (names in $EnginesFile) or -SelfOnly" }
    if (-not (Test-Path $EnginesFile)) { throw "engine file not found: $EnginesFile" }
    $ef = Get-Content -Raw -Encoding UTF8 $EnginesFile | ConvertFrom-Json
    $names = @($ef.engines.PSObject.Properties | ForEach-Object { $_.Name })
    foreach ($o in $Opponents) {
        $e = $ef.engines.$o
        if (-not $e) { throw "unknown opponent $o in ${EnginesFile} (known: $($names -join ', '))" }
        if ($e.disabled) { throw "opponent $o is disabled in ${EnginesFile}: $($e.disabled)" }
        $exe = if ([IO.Path]::IsPathRooted($e.path)) { $e.path } else { Join-Path $ef.enginesDir $e.path }
        if (-not (Test-Path $exe)) { throw "not found: $exe (opponent $o)" }
        $opts = @($e.options | Where-Object { $_ })
        $engineArgs += @("-engine", "cmd=$exe", "name=$o", "dir=$(Split-Path $exe)", "tc=$Tc") + $opts
    }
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
$barEngines = @("-engine", "cmd=$Barbarossa", "name=$EngName", "args=$(BarArgs $Config)", "dir=$eng", "tc=$TcBar") + $barHash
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

$shown = $fcArgs | ForEach-Object { if ($_ -match ' ') { "`"$_`"" } else { $_ } }   # copyable: quote args with spaces
Set-Content -Path (Join-Path $dir "command.txt") -Value ("`"$FastChess`" " + ($shown -join " "))
Set-Content -Path (Join-Path $dir "openings.txt") -Value "$Openings start $Start, $used openings"
if (-not $SelfOnly) { Copy-Item $EnginesFile (Join-Path $dir "engines.json") }   # the opponents as played
Write-Host "$Name : $($rounds * $perRound) games ($rounds rounds x ${perRound}: $seeds version(s) x $($Opponents.Count) opponents x 2 colours, and the versions against each other), tc $Tc (Barbarossa $TcBar, second version $Tc2),"
Write-Host "  concurrency $Concurrency, openings from $Start, output $dir"

$outFile = Join-Path $dir "fastchess.out"
$keep = '^\s*Rank\s+Name|^\s{1,4}\d+\s+\S+\s{2,}|(?i)warn|error|illegal|disconnect|crash|stall'
$drop = 'PV continues after threefold'               # fastchess warns at every such MagicTree PV
$sw = New-Object System.IO.StreamWriter($outFile, $true)
$sw.AutoFlush = $true
try {
    & $FastChess @fcArgs 2>&1 | ForEach-Object {
        $line = "$_"
        $sw.WriteLine($line)
        if ($ShowAll -or ($line -match $keep -and $line -notmatch $drop)) { Write-Host $line }
    }
} finally {
    $sw.Close()
}
