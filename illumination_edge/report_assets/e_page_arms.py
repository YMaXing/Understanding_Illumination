"""Arm registry for the continuous-Sobel (arm e) comparison pages; shared by e_page_data.py (metrics env) and
e_pages.py (da3 env). Plain Python, no dependencies.

Each arm: key, plain name, colour, bundle id (None for configuration 3), and per split the evaluation folder and run
name whose stored rows and solve checks the pages use (the 40k continuation where that evaluation's stability rule
continued an image). An arm with val = train = None is a reserved column: it is drawn as "solves pending" and enters
no number. To add e_conf or e_cand once their solves are scored, fill in bundle, val and train (and, if the folder
also holds configuration 3 or c, add the row-identity checks to SAME), then rerun e_page_data.py and e_pages.py.
"""

ARMS = [
    dict(key="cfg3", name="configuration 3", col="#4D4D4D", bundle=None,
         val=("stage6", "cfg3.batch20k"), train=("cfuse_train", "a_cfg3.snapshot20k")),
    dict(key="e", name="e · continuous Sobel", col="#D55E00", bundle="e_sobel_cont.g_none.r_frozen",
         val=("stage6", "info.e_long"), train=("stage1_rerank60", "e_sobel_cont.g_none.r_frozen")),
    dict(key="c", name="c · discrete + confidence", col="#E69F00", bundle="c_disc_conf.g_none.r_frozen",
         val=("stage6", "info.c_long"), train=("cfuse_train", "c_tr")),
    dict(key="cf", name="c_fuse_q02 · c + cue fusion (q02)", col="#0072B2", bundle="c_fuse_q02.g_none.r_frozen",
         val=("cfuse_val", "c_fuse_q02"), train=("cfuse_train", "c_fuse_q02")),
    dict(key="econf", name="e_conf", col="#BBBBBB", bundle=None, val=None, train=None),
    dict(key="ecand", name="e_cand", col="#BBBBBB", bundle=None, val=None, train=None),
]
SOLVED = [a for a in ARMS if a["val"] is not None]
PENDING = [a for a in ARMS if a["val"] is None]
BASE = ("cfg3", "e", "c")   # the display divisors come from these arms only, so adding a column never changes a panel

# rows that must be identical across folders: ((folder, run), (folder, run))
SAME = {
    "val": [(("stage6", "cfg3.batch20k"), ("cfuse_val", "cfg3.batch20k")), (("stage6", "info.c_long"), ("cfuse_val", "c_long"))],
    "train": [(("cfuse_train", "a_cfg3.snapshot20k"), ("stage1_rerank60", "a_cfg3.snapshot20k")),
              (("cfuse_train", "c_tr"), ("stage1_rerank60", "c_disc_conf.g_none.r_frozen"))],
}


def src(split):
    return {a["key"]: a[split] for a in SOLVED}
