# Recorded held-out experiment archives

The original eight-model run is distributed as the three-volume RAR archive
`REPAIRED_FIVE_SEEDS_20261107.part1.rar` through `part3.rar`, with 7,640 fold-level prediction records.

The standalone Weighted NB and Adaptive Weighted NBEM run is distributed as its **single original server-created archive**,
`ADDITIONAL_TWO_STANDALONE_20261215.rar`, containing 1,910 additional fold-level prediction records and eight original report/analysis files. Its SHA-256 and all 1,918 member-file hashes are specified in `additional_two_standalone_archives.json`.

Use `python scripts/restore_two_standalone.py verify` to authenticate the RAR bytes and scientific provenance, then `python scripts/restore_two_standalone.py restore --destination workspace` to extract and verify each source file. Extraction requires WinRAR, UnRAR or 7-Zip.
