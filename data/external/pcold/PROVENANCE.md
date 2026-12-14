# P-COLD - provenance

Copied (not moved) from `D:\Downloads\S.P. Jain\AIF\data\external\pcold` on 2026-12-09 by `scenariosense import-raw`.

* Dataset: Public Chinese Operational Loss Database (P-COLD), Zhu, Chang & Li (2024), Scientific Data.
* Repository: https://github.com/cy21peng/oprisk (cloned by the team 26 Nov 2026).
* What is here: the authors' extraction code and `train.xlsx` = **1,299 labelled Chinese news items**
  (fields: num, title, news, reason, losstype, business). The full 3,723-event database with loss amounts
  is NOT in this folder (it is distributed via Scientific Data / figshare).
* Role in ScenarioSense: cross-lingual training backbone for DL-1 only (CLAUDE.md §4, §7).
* Data files are git-ignored; re-create this folder with `python -m scenariosense import-raw`.

SHA-256 of train.xlsx at import: `b550f30f8bf41e076fce3b4b0d11541e5374d2ebad417880019b5a6003f2e828`
