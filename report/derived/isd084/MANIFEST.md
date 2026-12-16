# report/derived/isd084: recomputed 084 ISD diagnostic

Owner ruling: accepted as a recomputation. The three output files were recomputed by the committed script and are byte-identical to the uncommitted originals (which were not modified).

## Script

- `illumination_edge/report_assets/isd084_diag.py` @ b1e375d (blob 522ff04c5b5f188051b11a70aec791ebda79c400; SHA-256 037736e552b5f63de7aac3f731d4930fc055119056d26247c64484a3919bb03c; last change b1e375d 2026-12-14 14:51:33 -0800)
- `illumination_edge/report_assets/ra_common.py` @ b1e375d (blob 9e81456b4a01ee17482a6a5055957dd52adc4de0; SHA-256 4ed01975dd740626153a8e14e05b2985d7bfd9db7f4cf55aa4700799982cdbf2; last change 4f651ec 2026-12-12 20:23:51 -0800)
- runner: `scripts/report_tables/S_isd084_commit.py` (SHA-256 c9ccbe18b8ed7518369f2305d928fee97b6448b4aaa3e4df72ebdc39c165ff5b); run 2026-12-15T09:36:40-08:00, Python 3.11.17

## Outputs and match against the originals

| file | recomputed SHA-256 | original (path, mtime) | original SHA-256 | match |
|---|---|---|---|---|
| README.md | b30c8a874effac7f56c95c875d8eb6521c49385cbfc5af7c2fde4f80bab65cf6 | /mnt/f/NEU_Seattle/CS_7980 Research Capstone/Project/report_assets/review/isd084/README.md (2026-12-14T14:51:22-08:00) | b30c8a874effac7f56c95c875d8eb6521c49385cbfc5af7c2fde4f80bab65cf6 | identical |
| numbers.json | e1e4bd15017691ebbaae9df2f37e0929a31c02a5445b64fcf1ea4efa8bd1155f | /mnt/f/NEU_Seattle/CS_7980 Research Capstone/Project/report_assets/review/isd084/numbers.json (2026-12-14T14:51:22-08:00) | e1e4bd15017691ebbaae9df2f37e0929a31c02a5445b64fcf1ea4efa8bd1155f | identical |
| pairs.csv | 18ff414ec75288bda027836ef20d26666a0f976be9d9ca6cf26daa041cfbb93c | /mnt/f/NEU_Seattle/CS_7980 Research Capstone/Project/report_assets/review/isd084/pairs.csv (2026-12-14T14:51:22-08:00) | 18ff414ec75288bda027836ef20d26666a0f976be9d9ca6cf26daa041cfbb93c | identical |

## Shared inputs

| path | SHA-256 | role |
|---|---|---|
| /mnt/f/NEU_Seattle/CS_7980 Research Capstone/Project/pipeline_study/eval/stage6/results.json | 0cbee1117ae97fe52dc580f03c756e9a204b07e588ca66cc9525e36bef55a41e | Stage 6 (validation) results: val image list; SHA-256 recorded in DECISIONS 87f7ae3 (prefix 0cbee1117ae97fe52dc5) |
| /mnt/f/NEU_Seattle/CS_7980 Research Capstone/Project/pipeline_study/eval/stage6/rows.json | ad5f1244ab888099d93d7eb7f3ba170129a832a141b0cc9e2131855fe211a448 | validation per-pair rows: eligible / fail at tau 0.30 for configuration 3 (cfg3.batch20k), soft step + confidence (final.d_long), discrete + confidence (info.c_long); SHA-256 recorded in DECISIONS 87f7ae3 (prefix ad5f1244ab888099d93d) |
| /mnt/f/NEU_Seattle/CS_7980 Research Capstone/Project/report_assets/review/val_pairs/pairs_full.json | 6b9f597bce3c80c618a419d1e846260103b9b76bb325c440e2cdec48f0def153 | evaluator re-grade, stored patch medians PA_I / PB_I (gate); SHA-256 recorded in DECISIONS df8e584 (report-assets) |

## Per-image inputs (20 val images; pair files from tag annotations-v1.1, commit 90e30b7dc38a5106c6de7247bc02cd3c161af401)

| image | raw image SHA-256 | ISD map (configuration 3 bundle) SHA-256 | configuration 3 solve SHA-256 | pair file SHA-256 (blob) |
|---|---|---|---|---|
| acharya_mrudula_039 | 2ef8aa12e92681611c00e31ff1a561f32f3866fe3459fcdf343f3b3994537a6a | 21e70b5c0bb64141c6daaf6ade44fd80560fb9cbd635369d1c7388d65c4a5548 | fae8ede13e319a7919c5c69f62061b6a4eb5869aaab76a4d0662079c073eab37 | ca3096e24a577c68236e0113c11925bcc69704e8190772266856826160ea0756 (f3c54325e458) |
| acharya_mrudula_079 | 9dd40e43a4625818a217a7373e76a33b6f9e24794042c7332a98d0e0570c240f | 8f7501fa320a86e787ccc543156127054ee6a127d58f668eeeb45f2165d9f15f | af5847b206f10df1ff4b7d5915afb10a12916f8bb5378eba4a10afc59ae207dd | c1cd9a33c371d05563d5ec59a632a6daabc54b3e08612233d807ab6dc2098276 (54574ffd3ad7) |
| acharya_mrudula_094 | f1e5fad0558d03a67d958fc71e3bad417c913e69c5c1271af6f713876d615023 | 0b598e2535831ec99ff0d219179992c4a94ec137a9349c70e76db88cdbe78e9d | 4684e717b7198e1ac51bf7bf6db93f7a15630f22568b80b3308d1d85f5799acf | bbe504396670455d31a4be07a427330dd6f77f6014cc3d8c71a7b257cf577c70 (b2354ffce5fa) |
| adke_neel_026 | 28e34d1851734e2e6fb0226179f57fe91426407352161e36ff8ec04a963305d4 | 08329467a0e1038599a1b2de3e7da4914fe951ac28cbd6da4120dd3a5545de32 | fe27614df105b2a593d27de55227cdcd6953021da76f13f3bc2124536feae7c6 | ca6468366a67356a24d5c37fe10cc096695b8e31a25adc755a74663bc7e81c19 (195361ee951b) |
| adke_neel_074 | c8502c6636de82e7422fc67ed64f6e73c5b3fadb84e34d7d7f98596c7f406741 | e261c7a52c757299a447302afdeb7b5c339275a4501ed1e8d8cf48582379649f | cd093ae7b7dfa487ffd619331141d9cadfef675198df515e3bb4b15de6575c06 | efd88738099b76c595627e3305c3a7eb685fe794e70fcce09d5754ba7b807e43 (d4404c589c5b) |
| adke_neel_083 | 92a478ee4959b35ced6646b28c3fc0324b8d406f6a227c4f0d0a6096f818e65f | 90cfea04adb93b8d43eb7b3ab7f0d3704d919486d5469b373c3c66cc7b865821 | 243c27a83ff8819a0d32fced6a05c5f6bb36116b9b58175cfca6d36c0962d9c4 | 917f8b4c82b386a1a9f3c9a17cfdd7104a21d750a1289cb8f43177f74de2a312 (a92639a16188) |
| amir_adnan_023 | a16a5043104d56ccb94c3630f7c7caeb89c615f32c908bb01daf7769756d4224 | 6e63ebf220c5d7f355a87552240fb124627d1922d8d7d98f012325cf10a8abf8 | 6771e87a5bf321602a84544e619bdf56494c1418470dd274c077378ec83e9074 | 73fff8d0a1776277f758e4e5836922a5edf7d46223fd2395454869a9dd7aebd6 (36a5dd9c768e) |
| amir_adnan_037 | 818901041e103140fe1669c444a117041ceb9fa8fcf2a656abc4ab70fac6c7cd | ca7c65dd1bb607fdea65b7facec73abac671d6f7d38a4c5cfdc205c99dd6753e | 74d2828ffb5a985f3bb6ef99bc0c6ba5c98ccec0f52d7def3a75edf9aeeb33d5 | 8c23f7a8c2ab124cdc72e4dc0c4353c84303c68b33b9573246480255e1062005 (1285cf03e299) |
| baskar_akilan_004 | 3864a0e932fed8b6896e25a2a9b532ed55cdf790f8acd3e15213665f8a3d5ea7 | 5e8f68fb1989a4590809a568b5906633c0e900ae467c5743da6c2c26b57d1b07 | 6167faba80b4c018c9eb44010031e39438e719c2006a8dee0866dda813537eef | e441f2c5a64726baf00f236692f88f601ab8e5705887695141e7b1d6c64778c5 (506e551a139f) |
| baskar_akilan_005 | 15a27e6978ad66a2337351a800d3d21002a1d3c29767265eee7ec005566d391f | 9230152ec4de3970e6595a73bc1556bf79ab505b73530732bb1839e27eea11ce | a0a3ecce691e344483bfcd8d5259444e9f46924bed74364bfc6d1a15ce0ef36d | bbbd44d48da9c24aaca6a056039d8611adbd0de9cac11dd422efc7c181ab5c73 (e70ce5a60c39) |
| baskar_akilan_056 | 9f77a88a8886f052aeb86c673653a9ae57a09d8df87fb1ce4d9494da68503eb5 | aebe6e734921dec0af93c05df1a2d3ea190a1ff9cbeb0e377fbee2f8f73fa8ba | 830ed09edeb048d215b02f69bfc4c1737408b33cf31095f976184ec765a164e3 | 43864d72142598255cefcecd47b1812a44615627d6e1688058ea00d9bfa32051 (1372f12ea0fa) |
| baskar_akilan_072 | 887ad18a5ca716696ae9dea3e4f867b6790777464691f91c2b23a494e96f5a5b | 658c948c3cad4476365f212ea99bec6cae6b8dcbbd15410b074a9580cc5b46dc | 588ffdc582c8bd64f106610b497e15e8494dbcdfc83a0d0bd05bee725cff3c40 | 88313904eec0188b8dfe5f6825bdbf54b1c1b1938baf5ca4ce36fdf7e0290e96 (456bebb03031) |
| gade_surabhi_008 | 2b67559ddae5988defca7c4a6f3fd2a8e8c1c294860e72adc51f96df64d8cd6c | 61c58f6db89eb03f49ef8cdcf80c86e90d90ee704d8f7a614a33c3de1249b226 | 9fdc1dcf93fcc659a90edf2919ebc4c6a4f992611584ed902e3dbcb53c073412 | bb157d7dd20b2298a86692c50076dfb69af7797ad7052d467d163a89794db7e5 (5ca994dd74ef) |
| gade_surabhi_013 | 6c7b2c9a8d12c9c1bed4e9373e06452c26b352f9f1614b58fc7dcaa77c998543 | f5b579efff5a053d2a7c1ddb0ef34557e88b214edd273b7f6098882dbd614922 | 1b6a25ac2b1b741206e413e407153df8433d0c526a4b2d6d993a8b8852cc3f89 | 9fcc1a441b043b0910c23d5d25dedafb41c91bc0a27c0003c0f353af0779d885 (025ef45b4a6b) |
| gade_surabhi_046 | 18346ea61c43ea73de8164ad9e4ed86b3f2274fff5316951bbd4e825aa2badeb | a33890a6fbfc588269f84174174e0fde07c81111c49b25694984b960a3c82c55 | 0fee1a6c239bb820ab8157166037808e70cc5cd111096cead5d3a246ab06066c | 68f7b38517134bcd4b1bc16866e3c6bfac711e2ffea41119204bfc339cdd158a (8852efc3c719) |
| taiwei_cui_084 | 02d7bf3ad19ccb2d0e700042d1f4b55efb945ab730ffbca7a2bb3a3c2cb00edb | 5c5de6c79774738d230ced32120922e60665e08e2371a0b129eb4a5b3274bb73 | 89fb425d9f26aafc5dd86445f15530492fde264591438d68582a5c964437a720 | 45f6e3fb6b182d8d1d5e379cb759d9c87bf99aa943fccaad39ead709d42b5a23 (02c0d15535ca) |
| visaria_keval_017 | 25e41133f02f1805f8154a6bfdc21e6cf1af306a80ef95589a5b8f865c828f3c | 2c97f47cbd72a03d633ddf03fe89d7579fa9e13730add295791929ab9b4002b5 | 7390c3502dba5dee2035f566d55cba616967bf21de74d55874631c4d8d06888b | 2c3add3237cb69d9db69303a3620855bbbbb1c05aac4aeda64ec4da81b4e3d46 (1a82ede7a9f0) |
| visaria_keval_036 | dd81564c494b97ad2673e15ba856d7074096b46627a2f049caef6780e559d4af | 4ab2be04669cb9789632672d51cf20b0f3e7ad89617eb07694864ab3b64eee48 | 47e67e11502ffc2564193a27a0369479403daa3e88a88899b4f3b9555310ef1d | 5fef7c52ec3480f29273d5a1a972a7712ef496eb33c21f1a3c956de5b380cafa (68a2ddd6cb21) |
| visaria_keval_069 | 4b684073cfa946c0c182d19d3a994e9899cf6e4ad3cb489c7a6c6f359180091b | 041620e553508f4c637ed05069963a511e0eaea80ceec842bf81e85db347f732 | 0f3b46192de8b4d8efb03a59de88836d5997d9def088d9df38c88c89e1695bee | 6a08a9e033b971c3252835b15a93f5986b9b1e9e944911f5bea5ea7594f2720b (db5f610b7520) |
| visaria_keval_074 | a77f93c24eed903b7f87c550609179c8317bf027ab64cd4f8c4612ca2e6989ec | e826a14da7b1ef5b74f59abff46200e123981f0af60b177e70eee0b45b589bff | 42fba69092efd752f1f57fcb85c43efd39933eff49c57a4b93ed8ca1cd27a88a | bd65f697a39d76e7c2332cb638ed2ccafb144269d68d352743f5b80385d3c2ac (45810c57b05b) |

Paths: raw image = the soft step + confidence optimum.json's inputs.image (`codebase/training/outputs/phase7m/M/e2e_cfg3/<image>/images/<image>.tif`); ISD map = `codebase/training/outputs/phase7m/M/batch_cfg3/<image>/bundle/<image>.npz` (key isd); configuration 3 solve = `codebase/training/outputs/phase7m/M/batch_cfg3/<image>/<image>_optimum.npz` (not read by the diagnostic; its evaluation enters through rows.json); pair file = `annotations-v1.1:metrics/annotations/<image>.json`. Full paths and the optimum.json pointers' SHA-256 are in manifest.json.

## 084 shadow-pair failures per arm, by pair group (tau 0.30; from pairs.csv)

| pair group | shadow pairs | eligible | configuration 3 | discrete + confidence | soft step + confidence |
|---|---|---|---|---|---|
| the line (upper rail line) | 51 | 51 | 48 | 51 | 51 |
| blue wall (lower rail band + wall cast shadow) | 39 | 39 | 7 | 12 | 16 |
| lower rail band (part of the wall) | 33 | 33 | 6 | 7 | 11 |
| wall cast shadow (part of the wall) | 6 | 6 | 1 | 5 | 5 |
| stone stairs (steps) | 7 | 7 | 0 | 0 | 0 |
| all shadow pairs on 084 | 97 | 97 | 55 | 63 | 67 |

Checks:

- OK: line failures equal numbers.json line_failures
- OK: 084 total failing, configuration 3: 55 == df8e584 121 - 66
- OK: 084 total failing, discrete + confidence: 63 == df8e584 137 - 74
- OK: 084 total failing, soft step + confidence: 67 == df8e584 159 - 92
- OK: 084 eligible shadow pairs 97 (d807f41 / df8e584: 563 - 466)
