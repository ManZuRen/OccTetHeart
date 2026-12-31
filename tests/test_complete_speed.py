import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from occtetheart.complete_speed import plan
from occtetheart.benchmark_occupancy import arm_backends, is_speed_extension


class CompleteSpeed(unittest.TestCase):
    def test_upgrade_and_partial(self):
        for study,base in (("projection_occ","cuda_combined200"),("occupancy","combined200")):
            with self.subTest(study=study), TemporaryDirectory(dir=".") as folder:
                out=Path(folder).resolve()
                arms=[k+"_"+base for k in ("fused","tile","graph","both")]
                def protocol(names):
                    return dict(methods=names,study=study,seed=123,threads=4,eval_device="cuda",
                        snapshot_every=25,projection_weight=.1,inn_lr=.001,visualize=False,
                        cases={"tube":str(out/"cases"/"tube")},sample_every="5",
                        nvp_steps={m:200 for m in names},
                        projection_backend={m:arm_backends(m)[0] for m in names},
                        occupancy_backend={m:arm_backends(m)[1] for m in names})
                old,new=protocol(arms[:2]),protocol(arms)
                self.assertTrue(is_speed_extension(old,new))
                self.assertFalse(is_speed_extension(old,dict(new,seed=42)))
                self.assertFalse(is_speed_extension(old,dict(new,cases={})))
                for count in (2,3,4):
                    (out/"protocol.json").write_text(json.dumps(old if count==2 else new))
                    for m in arms[:count]:
                        run=out/"runs"/"tube"/m
                        run.mkdir(parents=True,exist_ok=True)
                        (run/"benchmark_done.json").touch()
                    _,cmd,missing=plan(out)
                    self.assertEqual(missing,[("tube",m) for m in arms[count:]])
                    self.assertEqual("--extend-speed" in cmd,count==2)
                    self.assertEqual(cmd[cmd.index("--seed")+1],"123")
