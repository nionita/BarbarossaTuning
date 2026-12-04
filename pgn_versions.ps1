# Score of two Barbarossa versions in a gauntlet of run_uci_games.ps1 (-Config2 / -Barbarossa2): read from the
# PGN(s) while the run plays or after it, several runs pooled (fastchess's console table mixes both versions with
# the opponents and scrolls away).
#
# Per version against the opponents (head-to-head games apart): W/D/L, score, Elo with a 95% interval; per
# opponent; the head-to-head games; and the difference of the two versions against the opponents, paired by the
# game start (FEN tag), opponent and colour: both versions play the same openings, the paired error is smaller
# than the two errors together. Games of a pair still running count unpaired (in the totals, not in the pairs).
# fastchess keeps only as many openings as rounds and gives each game pair the next one, cycling through them
# (9 game pairs per round with 2 versions and 4 opponents: each opening comes back 9 times, once for every
# version-opponent pair): the partner game of a pair can come late in the run, so while the run plays many pairs
# are not complete yet; the unpaired difference (all games) is printed too.
#
# Example (MEMO, from C:\Learn\Tune\hvar\ugames):
#   .\pgn_versions.ps1 -Pgn bsw-g1\games.pgn,bsw-g2\games.pgn -A r100b -B r100b-bs5
param(
    [Parameter(Mandatory = $true)][string[]]$Pgn,
    [Parameter(Mandatory = $true)][string]$A,       # first version (reference)
    [Parameter(Mandatory = $true)][string]$B        # second version (candidate): the difference is B - A
)

function Elo([double]$s) {
    if ($s -le 0.0 -or $s -ge 1.0) { return [double]::NaN }
    return -400.0 * [math]::Log10(1.0 / $s - 1.0)
}

function Summary($pts) {
    # $pts: list of points (1, 0.5, 0) of one side; Elo and 95% interval at game level
    $n = $pts.Count
    if ($n -eq 0) { return "no games" }
    $w = @($pts | Where-Object { $_ -eq 1.0 }).Count
    $d = @($pts | Where-Object { $_ -eq 0.5 }).Count
    $l = $n - $w - $d
    $s = ($w + 0.5 * $d) / $n
    $var = (($w * (1.0 - $s) * (1.0 - $s)) + ($d * (0.5 - $s) * (0.5 - $s)) + ($l * $s * $s)) / $n
    $se = [math]::Sqrt($var / $n)
    $e = Elo $s
    $hi = Elo ([math]::Min(0.9999, $s + 1.96 * $se))
    $lo = Elo ([math]::Max(0.0001, $s - 1.96 * $se))
    $script:lastElo = $e
    $script:lastHw = ($hi - $lo) / 2
    return ("{0,5} games  W/D/L {1,4} / {2,4} / {3,4}  {4,5:N1}%  Elo {5,7:N1} +- {6,5:N1}" -f $n, $w, $d, $l, (100 * $s), $e, (($hi - $lo) / 2))
}

$games = New-Object System.Collections.Generic.List[object]
foreach ($file in $Pgn) {
    $tags = @{}
    # fastchess keeps the PGN open for writing: open it shared, not with File.ReadLines
    $fs = New-Object System.IO.FileStream((Resolve-Path $file).Path, [System.IO.FileMode]::Open,
                                          [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
    $rd = New-Object System.IO.StreamReader($fs)
    $text = $rd.ReadToEnd()
    $rd.Close()
    foreach ($line in ($text -split "\r?\n")) {
        if ($line -match '^\[(\w+) "(.*)"\]$') {
            $tags[$Matches[1]] = $Matches[2]
        } elseif ($tags.Count -gt 0 -and $line -match '^\s*$' -and $tags.ContainsKey("Result") -and $tags.ContainsKey("_moves")) {
            $games.Add([pscustomobject]@{ White = $tags["White"]; Black = $tags["Black"]; Result = $tags["Result"]; Fen = $tags["FEN"]; File = $file })
            $tags = @{}
        } elseif ($tags.Count -gt 0 -and $line -notmatch '^\s*$') {
            $tags["_moves"] = $true
        }
    }
    if ($tags.ContainsKey("Result") -and $tags.ContainsKey("_moves")) {
        $games.Add([pscustomobject]@{ White = $tags["White"]; Black = $tags["Black"]; Result = $tags["Result"]; Fen = $tags["FEN"]; File = $file })
    }
}
$games = @($games | Where-Object { $_.Result -in @("1-0", "0-1", "1/2-1/2") })

function Points($g, [string]$who) {
    $r = switch ($g.Result) { "1-0" { 1.0 } "0-1" { 0.0 } default { 0.5 } }
    if ($g.White -eq $who) { return $r } else { return 1.0 - $r }
}

Write-Host ("{0} finished games in {1}" -f $games.Count, ($Pgn -join ", "))
$h2h = @($games | Where-Object { ($_.White -eq $A -and $_.Black -eq $B) -or ($_.White -eq $B -and $_.Black -eq $A) })
$pairs = @{}
$eloV = @{}
$hwV = @{}
foreach ($v in @($A, $B)) {
    $mine = @($games | Where-Object { ($_.White -eq $v -or $_.Black -eq $v) -and -not (($_.White -eq $A -and $_.Black -eq $B) -or ($_.White -eq $B -and $_.Black -eq $A)) })
    Write-Host ""
    Write-Host ("{0,-12} against the opponents: {1}" -f $v, (Summary @($mine | ForEach-Object { Points $_ $v })))
    $eloV[$v] = $script:lastElo
    $hwV[$v] = $script:lastHw
    $byOpp = $mine | Group-Object { if ($_.White -eq $v) { $_.Black } else { $_.White } } | Sort-Object Name
    foreach ($o in $byOpp) {
        Write-Host ("    {0,-14} {1}" -f $o.Name, (Summary @($o.Group | ForEach-Object { Points $_ $v })))
    }
    foreach ($g in $mine) {
        $opp = if ($g.White -eq $v) { $g.Black } else { $g.White }
        $col = if ($g.White -eq $v) { "w" } else { "b" }
        $key = "$($g.File)|$($g.Fen)|$opp|$col"
        if (-not $pairs.ContainsKey($key)) { $pairs[$key] = @{} }
        $pairs[$key][$v] = Points $g $v
    }
}
Write-Host ""
Write-Host ("head-to-head, {0}: {1}" -f $B, (Summary @($h2h | ForEach-Object { Points $_ $B })))

Write-Host ""
Write-Host ("{0} - {1} against the opponents, all games: Elo {2:+0.0;-0.0} +- {3:N1} (95%, unpaired)" -f $B, $A, ($eloV[$B] - $eloV[$A]), [math]::Sqrt($hwV[$A] * $hwV[$A] + $hwV[$B] * $hwV[$B]))
$diffs = @($pairs.Values | Where-Object { $_.ContainsKey($A) -and $_.ContainsKey($B) } | ForEach-Object { $_[$B] - $_[$A] })
$sa = @($pairs.Values | Where-Object { $_.ContainsKey($A) -and $_.ContainsKey($B) } | ForEach-Object { $_[$A] })
if ($diffs.Count -gt 1) {
    $n = $diffs.Count
    $mean = ($diffs | Measure-Object -Average).Average
    $var = (($diffs | ForEach-Object { ($_ - $mean) * ($_ - $mean) } | Measure-Object -Sum).Sum) / ($n - 1)
    $se = [math]::Sqrt($var / $n)
    $s0 = ($sa | Measure-Object -Average).Average
    $sMid = [math]::Min(0.99, [math]::Max(0.01, $s0 + $mean / 2))
    $k = 400.0 / ([math]::Log(10.0) * $sMid * (1.0 - $sMid))   # Elo per score point near the pair's score
    Write-Host ""
    Write-Host ("{0} - {1} against the opponents, {2} paired games: score {3:+0.0;-0.0}%, Elo {4:+0.0;-0.0} +- {5:N1} (95%, paired)" -f $B, $A, $n, (100 * $mean), ($k * $mean), ($k * 1.96 * $se))
}
