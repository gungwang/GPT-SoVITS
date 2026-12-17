# Launch GPT-SoVITS inference on an Intel Arc GPU (XPU) from the local venv.
#   .\go-xpu.ps1            -> api_v2 server on http://127.0.0.1:9880
#   .\go-xpu.ps1 webui      -> fast inference WebUI on http://127.0.0.1:9872
#   .\go-xpu.ps1 api 9890   -> api_v2 on a custom port
param(
    [ValidateSet("api", "webui")] [string]$Mode = "api",
    [int]$Port = 0
)
$ErrorActionPreference = "Stop"
chcp 65001 | Out-Null
Set-Location $PSScriptRoot

$python = Join-Path $PSScriptRoot "venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "venv not found: $python" }

# torchcodec (used by torchaudio.load) needs shared FFmpeg DLLs
$env:PATH = "$(Join-Path $PSScriptRoot 'venv\ffmpeg\bin');$env:PATH"
$env:PYTHONIOENCODING = "utf-8"
$env:is_half = "True"
# Same import roots webui.py registers via users.pth
$r = $PSScriptRoot
$env:PYTHONPATH = "$r;$r\GPT_SoVITS;$r\GPT_SoVITS\BigVGAN;$r\tools;$r\tools\asr;$r\tools\uvr5"
$env:no_proxy = "localhost, 127.0.0.1, ::1"

& $python -c "import torch,sys; ok=torch.xpu.is_available(); print('XPU:', torch.xpu.get_device_name(0) if ok else 'not available'); sys.exit(0 if ok else 1)"
if ($LASTEXITCODE -ne 0) { Write-Warning "Intel XPU not detected; inference will fall back to CPU." }

if ($Mode -eq "api") {
    if ($Port -eq 0) { $Port = 9880 }
    # tts_infer.yaml asks for cuda; TTS_Config falls back to xpu when CUDA is absent
    & $python api_v2.py -a 127.0.0.1 -p $Port -c GPT_SoVITS/configs/tts_infer.yaml
} else {
    if ($Port -ne 0) { $env:infer_ttswebui = "$Port" }
    & $python GPT_SoVITS/inference_webui_fast.py zh_CN
}
