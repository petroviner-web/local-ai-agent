# Creates the test recording used by the "media-*" eval questions:
# data/inbox/test_media/sastanak.wav, a ~56 s fictional project meeting read by Windows' built-in
# speech synthesizer (English voice). Then index it from the Knowledge tab (folder inbox/test_media).
Add-Type -AssemblyName System.Speech
$dir = Join-Path $PSScriptRoot "..\data\inbox\test_media"
New-Item -ItemType Directory -Force $dir | Out-Null
$text = @"
Project status meeting, December eighth. Present are Ana and Marko.
First topic: the mobile app. The deadline for the first public version was moved from Friday to Wednesday, December sixteenth, because the payment screen still has two bugs.
Second topic: the new server. The approved budget is twelve hundred euros. Marko will set up nightly backups to the cloud and keep copies for thirty days.
Third topic: testing. Ana suggested that every new feature gets at least five automatic tests before it is merged.
The next meeting is on Monday at ten in the morning. Thank you all, that is everything for today.
"@
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.Rate = -1
$s.SetOutputToWaveFile((Join-Path $dir "sastanak.wav"))
$s.Speak($text)
$s.Dispose()
Write-Output "written $dir\sastanak.wav"
