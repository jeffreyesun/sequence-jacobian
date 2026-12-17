"""SunStageBlock with `device='gpu'`, against the same block on the CPU; skipped without a working CUDA."""

import importlib.util
import os

import numpy as np
import pytest

# Checked without importing: importing juliacall starts Julia, which must wait until the
# runtime has registered the Julia package.
if importlib.util.find_spec("juliacall") is None:
    pytest.skip("juliacall is not installed", allow_module_level=True)

from sequence_jacobian.blocks.sun_stage_block import SunStageBlock
from sequence_jacobian.blocks.support.sun_stage_block import julia_runtime
from sequence_jacobian.blocks.support.sun_stage_block import recipe as mirror
from sequence_jacobian.blocks.support.sun_stage_block.recipe import (
    CRRA, Discrete, GriddedContinuous, GriddedLayout, at_end, chain, julia_closure,
)

from .household_twins import CALIBRATION, INCOME_KERNEL, T, agrees, aiyagari_recipe

MODEL = os.path.join(os.path.dirname(__file__), '..', 'julia_models', 'aiyagari.jl')


@pytest.fixture(scope='module')
def cuda():
    """CUDA.jl with scalar indexing disallowed, so a GPU run that falls back to the host fails."""
    try:
        cuda = julia_runtime.cuda()
    except Exception as e:
        pytest.skip(f"CUDA.jl does not load: {str(e).splitlines()[0]}")
    if not cuda.functional():
        pytest.skip("CUDA.jl finds no functional GPU")
    cuda.allowscalar(False)
    return cuda


def closure_recipe():
    """The Aiyagari household of `aiyagari_recipe` with its budget map a Julia closure, which a GPU runs."""
    space = GriddedLayout(wealth=GriddedContinuous(0.0, 12.0, 30), income=Discrete([0.5, 1.5]))
    budget = julia_closure(julia_runtime.julia().seval(
        "(; wealth, income, env) -> (1 + env.r) * wealth + env.w * income"), reads=('r', 'w'))
    return chain(mirror.MarkovStage(space, axis="income", transition_matrix=INCOME_KERNEL),
                 mirror.WealthChangeStage(space, axis="wealth", wealth_post=budget),
                 mirror.ConsumptionSavingsStage(space, axis="wealth", utility=CRRA(1), **{'β': 0.96})
                 ).with_moments(K_supplied=at_end("wealth"))


def assert_on_device(block):
    """The buffers a block's chain seats its steady state in are CUDA arrays."""
    jl = julia_runtime.julia()
    hs = jl.HouseholdStages
    for buffer in (hs.V_start_buffer(block._chain), getattr(hs, 'Λ_end_buffer')(block._chain)):
        assert 'CuArray' in str(jl.string(jl.typeof(buffer)))


@pytest.fixture(scope='module')
def aiyagari_pair(cuda):
    """The Julia-built Aiyagari household on the GPU and on the CPU, each with its steady state."""
    gpu = SunStageBlock(MODEL, 'aiyagari_household', name='gpu', inputs=['r', 'w'], device='gpu')
    cpu = SunStageBlock(MODEL, 'aiyagari_household', name='cpu', inputs=['r', 'w'])
    assert_on_device(gpu)
    return gpu, cpu, gpu.steady_state(CALIBRATION), cpu.steady_state(CALIBRATION)


def test_a_gpu_block_is_the_cpu_block(cuda):
    """A Julia-built chain on the GPU: steady state and finite-difference Jacobian, values back as numpy arrays."""
    gpu = SunStageBlock(MODEL, 'aiyagari_household', name='gpu', inputs=['r', 'w'], device='gpu')
    cpu = SunStageBlock(MODEL, 'aiyagari_household', name='cpu', inputs=['r', 'w'])
    assert_on_device(gpu)
    agrees(gpu, cpu, ['K_supplied'])


def test_a_gpu_blocks_dual_jacobian_is_the_cpu_blocks(cuda):
    """A recipe on the GPU differentiates in dual numbers as the same recipe does on the CPU."""
    gpu = SunStageBlock.from_chain(closure_recipe(), name='gpu_dual', device='gpu')
    cpu = SunStageBlock.from_chain(closure_recipe(), name='cpu_dual')
    assert_on_device(gpu)
    ss_gpu, ss_cpu = gpu.steady_state(CALIBRATION), cpu.steady_state(CALIBRATION)
    J_gpu = gpu.jacobian(ss_gpu, ['r', 'w'], ['K_supplied'], T, mode='dual')
    J_cpu = cpu.jacobian(ss_cpu, ['r', 'w'], ['K_supplied'], T, mode='dual')
    J_fd = cpu.jacobian(ss_cpu, ['r', 'w'], ['K_supplied'], T)
    for i in ('r', 'w'):
        scale = np.abs(J_cpu['K_supplied', i]).max()
        assert np.abs(J_gpu['K_supplied', i] - J_cpu['K_supplied', i]).max() < 1e-10 * scale
        assert np.abs(J_gpu['K_supplied', i] - J_fd['K_supplied', i]).max() < 1e-6 * scale


def test_a_python_recipe_on_the_gpu_is_the_cpu_recipe(cuda):
    """A chain with a Python budget source runs on the GPU as it does on the CPU."""
    gpu = SunStageBlock.from_chain(aiyagari_recipe(), name='py_gpu', device='gpu')
    cpu = SunStageBlock.from_chain(aiyagari_recipe(), name='py_cpu')
    assert_on_device(gpu)
    agrees(gpu, cpu, ['K_supplied'])


def test_a_gpu_blocks_nonlinear_impulse_is_the_cpu_blocks(aiyagari_pair):
    """A small `r` shock moves capital on the GPU as it does on the CPU."""
    gpu, cpu, ss_gpu, ss_cpu = aiyagari_pair
    shock = {'r': 1e-3 * 0.9 ** np.arange(T)}
    K_gpu = gpu.impulse_nonlinear(ss_gpu, shock)['K_supplied']
    K_cpu = cpu.impulse_nonlinear(ss_cpu, shock)['K_supplied']
    assert np.abs(K_gpu - K_cpu).max() < 1e-11 * np.abs(K_cpu).max()


def test_a_gpu_blocks_envelope_jacobian_is_the_cpu_blocks(aiyagari_pair):
    """The envelope Jacobian on the GPU is the CPU's."""
    gpu, cpu, ss_gpu, ss_cpu = aiyagari_pair
    J_gpu = gpu.jacobian(ss_gpu, ['r', 'w'], ['K_supplied'], T, method='envelope')
    J_cpu = cpu.jacobian(ss_cpu, ['r', 'w'], ['K_supplied'], T, method='envelope')
    for i in ('r', 'w'):
        scale = np.abs(J_cpu['K_supplied', i]).max()
        assert np.abs(J_gpu['K_supplied', i] - J_cpu['K_supplied', i]).max() < 1e-10 * scale
