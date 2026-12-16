import ast
import os
import sys
import unittest
from pathlib import Path
SCRIPTS=Path(__file__).resolve().parent
SRC=SCRIPTS.parent/'src'
for _d in (SCRIPTS,SRC):
    if str(_d) not in sys.path:sys.path.insert(0,str(_d))
for m in ('corpus','encode'):   # another test may have imported the /tmp/vgc-pilot/src staging copy
    if m in sys.modules and Path(sys.modules[m].__file__).resolve().parent!=SRC.resolve():del sys.modules[m]
import numpy as np
import torch
from beartype import beartype
from jaxtyping import Float, Int64, TypeCheckError, jaxtyped
from phase_timer import PhaseTimer, TotalsPhaseTimer

# corpus reads /tmp/vgc-pilot/data/*.json at import, so it and encode load inside the one test that needs them.
TEAMS=Path('/tmp/vgc-pilot/vgc-bench/teams/reg_mb')
BPE_TENSOR_MODULES=(
    'ettin_mdlm_data.py',
    'ettin_mdlm_checkpoint.py',
    'ettin_mdlm_precision.py',
    'ettin_mdlm_objective.py',
    'ettin_mdlm_sample.py',
    'ettin_mdlm_train.py',
    'ettin_mdlm_profile.py',
    'net84_bpe_data.py',
    'net84_bpe_models.py',
    'net84_bpe_train.py',
)
MODAL_LAUNCHERS=(
    'ettin_mdlm_modal.py',
    'ettin_mdlm_profile_modal.py',
    'net84_bpe_modal.py',
)


@jaxtyped(typechecker=beartype)
def ids(a) -> Int64[np.ndarray, " fields"]:
    return a


@jaxtyped(typechecker=beartype)
def _takes_optional_timer(
    x: Float[torch.Tensor, "b l"],
    timer: PhaseTimer | None = None,
) -> Float[torch.Tensor, "b l"]:
    del timer
    return x


class ShapeCheckTests(unittest.TestCase):
    """jaxtyping with beartype rejects a return value whose dtype or rank breaks the annotation."""
    def test_one_dimensional_int64_passes(self):
        ids(np.zeros(48,dtype=np.int64))

    def test_wrong_dtype_raises(self):
        with self.assertRaises(TypeCheckError):ids(np.zeros(48,dtype=np.int32))

    def test_wrong_rank_raises(self):
        with self.assertRaises(TypeCheckError):ids(np.zeros((6,8),dtype=np.int64))

    def test_bpe_tensor_modules_omit_future_annotations(self):
        """#666: PEP 563 stringified annotations silently degrade jaxtyping checks to Any."""
        offenders=[]
        for name in BPE_TENSOR_MODULES:
            tree=ast.parse((SCRIPTS/name).read_text(),filename=name)
            has_future=any(
                isinstance(n,ast.ImportFrom) and n.module=='__future__'
                and any(a.name=='annotations' for a in n.names)
                for n in tree.body
            )
            if has_future:offenders.append(name)
        self.assertEqual(offenders,[])

    def test_phase_timer_protocols_work_with_beartype(self):
        """#666: PhaseTimer must be @runtime_checkable so @jaxtyped(typechecker=beartype) accepts it."""
        self.assertTrue(getattr(PhaseTimer,'_is_runtime_protocol',False))
        self.assertTrue(getattr(TotalsPhaseTimer,'_is_runtime_protocol',False))
        out=_takes_optional_timer(torch.zeros((2,4),dtype=torch.float32),timer=None)
        self.assertEqual(tuple(out.shape),(2,4))
        with self.assertRaises(TypeCheckError):
            _takes_optional_timer(torch.zeros((2,),dtype=torch.float32),timer=None)

    def test_outer_jaxtyped_wraps_torch_compile_boundary(self):
        """#666: outer @jaxtyped(typechecker=beartype) over inner torch.compile passes valid tensors and rejects mismatches."""
        def _kernel(x: torch.Tensor) -> torch.Tensor:
            return x*2.0

        compiled=torch.compile(_kernel,backend='eager',fullgraph=True)

        @jaxtyped(typechecker=beartype)
        def boundary(x: Float[torch.Tensor, "b l"]) -> Float[torch.Tensor, "b l"]:
            return compiled(x)

        out=boundary(torch.ones((2,3),dtype=torch.float32))
        self.assertEqual(tuple(out.shape),(2,3))
        with self.assertRaises(TypeCheckError):
            boundary(torch.ones((2,),dtype=torch.float32))

    def test_modal_launchers_install_jaxtyping_and_beartype(self):
        """#666: Option 1 runs @jaxtyped(typechecker=beartype) live on Modal and Colab too."""
        for name in MODAL_LAUNCHERS:
            txt=(SCRIPTS/name).read_text()
            self.assertIn('jaxtyping',txt,f'{name} missing jaxtyping in PACKAGES')
            self.assertIn('beartype',txt,f'{name} missing beartype in PACKAGES')

    @unittest.skipUnless(os.path.isdir(TEAMS), f'team corpus not on this machine ({TEAMS})')
    def test_real_encoder_on_corpus_team(self):
        from corpus import load_corpus
        from encode import Vocab, NF
        teams,_=load_corpus()
        x=Vocab(teams).encode(teams[0])
        self.assertEqual((x.dtype,x.shape),(np.int64,(6*NF,)))


if __name__=='__main__':
    unittest.main()
