$frontendDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$portableNodeDir = Join-Path $frontendDir '..\.tools\node-v22.23.3-win-x64'

Push-Location $frontendDir
try {
    if (Test-Path -LiteralPath (Join-Path $portableNodeDir 'npm.cmd')) {
        $resolvedNodeDir = (Resolve-Path -LiteralPath $portableNodeDir).Path
        $env:Path = "$resolvedNodeDir;$env:Path"
        & (Join-Path $resolvedNodeDir 'npm.cmd') run dev
    } elseif (Get-Command npm.cmd -ErrorAction SilentlyContinue) {
        & npm.cmd run dev
    } else {
        throw 'Node.js 22.12+ is required to run the React workspace.'
    }
} finally {
    Pop-Location
}
