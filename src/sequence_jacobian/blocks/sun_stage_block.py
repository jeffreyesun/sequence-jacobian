"""The SSJ block of the HouseholdStages integration."""

import copy
import numpy as np

from .block import Block
from ..classes import SteadyStateDict, ImpulseDict, JacobianDict
from ..determinacy import evaluate_laurent, laurent_from_fake_news
from ..utilities.ordered_set import OrderedSet
from .support.sun_stage_block import julia_runtime
from .support.sun_stage_block.recipe import build_chain, julia_reads


class SunStageBlock(Block):
    """
    A household block which uses HouseholdStages.jl on the backend.

    Give `inputs` by hand when a Julia closure, or a Python source taking `env` whole without
    `reads=`, reads the calibration. The outputs are the chain's scalar moments; a moment attached
    with `by=` sits in the internals beside `V`, `D` and the integrands and policies, by name.
    `device='gpu'` moves the chain to a CUDA GPU, with CUDA.jl added to juliacall's environment.

    `options` for the Jacobian: `mode` 'fd' or 'dual', `h` the step of 'fd', and `method` 'sweep'
    or 'envelope', the latter taking `generator`, `tol` and `envelope_tol`. A chain holding a
    Python callable differentiates with 'fd' and 'sweep' only.
    """

    def __init__(self, julia_file, builder, name, inputs=None, outputs=None, builder_args=(), builder_kwargs=None,
                 device='cpu'):
        module = julia_runtime.module(julia_file)
        chain = getattr(module, builder)(*builder_args, **(builder_kwargs or {}))
        if inputs is None:
            inputs = [str(k) for k in julia_runtime.adapter().env_names(chain)]
        self._adopt(name, chain, inputs, outputs, device)

    @classmethod
    def from_chain(cls, recipe, name, outputs=None, device='cpu'):
        """
        A block from `recipe`, a chain written with `support.sun_stage_block.recipe`, its inputs sorted:
        the fields the chain reports and those its marked Julia closures read.
        """
        block = cls.__new__(cls)
        chain = build_chain(recipe)
        fields = {str(k) for k in julia_runtime.adapter().env_names(chain)} | julia_reads(recipe)
        block._adopt(name, chain, sorted(fields), outputs, device)
        return block

    def _adopt(self, name, chain, inputs, outputs, device):
        self.name = name
        super().__init__()
        self._chain = self._on_device(chain, device)

        # The chain's own field names, which `remap` leaves alone; `inputs` is the DAG's view.
        self._env_fields = list(inputs)
        self.inputs = OrderedSet(inputs)
        if outputs is None:
            outputs = [str(k) for k in julia_runtime.adapter().scalar_moment_names(chain)]
        self.outputs = OrderedSet(outputs)
        arrays = [str(k) for k in julia_runtime.adapter().array_names(chain)]
        shadowed = sorted({'V', 'D'} & set(arrays))
        if shadowed:
            raise ValueError(f"{name}: a moment or integrand named {shadowed} would replace the block's own; "
                             "rename it")
        self.internals = OrderedSet(['V', 'D', *arrays])

    def _on_device(self, chain, device):
        """`chain` on `device`, 'cpu' or 'gpu', its arrays moved to CUDA's `CuArray` on the GPU."""
        if device == 'cpu':
            return chain
        return julia_runtime.julia().HouseholdStages.to_device(chain, julia_runtime.cuda().CuArray)

    def __repr__(self):
        return f"<SunStageBlock '{self.name}'>"

    def __deepcopy__(self, memo):
        # Every method re-seats the chain from its steady state, so copies share it.
        other = copy.copy(self)
        for k, v in self.__dict__.items():
            if k != '_chain':
                setattr(other, k, copy.deepcopy(v, memo))
        return other

    '''The four block methods, plus the symbol'''

    def _steady_state(self, calibration):
        env = self._env(calibration)
        res = getattr(julia_runtime.adapter(), 'steady_state!')(self._chain, env)
        moments = {str(k): float(v) for k, v in res['moments'].items()}
        arrays = {str(k): np.array(v) for k, v in res['arrays'].items()}
        internals = {k: np.array(res[k]) for k in ('V', 'D')} | arrays
        return SteadyStateDict({**env, **moments}, {self.name: internals})

    def _jacobian(self, ss, inputs, outputs, T, mode='fd', h=None, method='sweep', generator='tangent',
                  tol=None, envelope_tol=None):
        J = self._per_pair('jacobians', np.array, ss, inputs, outputs, T, mode=mode, method=method,
                              generator=generator, tol=tol, envelope_tol=envelope_tol, h=h)
        return JacobianDict(J, outputs, inputs, name=self.name, T=T)

    def _impulse_nonlinear(self, ss, inputs, outputs, internals, ss_initial):
        T = inputs.T
        self._seat(ss)
        initial = ss if ss_initial is None else ss_initial
        D_0 = initial.internals[self.name]['D']
        V_T = ss.internals[self.name]['V']

        env_path = {k: np.full(T, ss[k], dtype=float) for k in self._env_fields}
        for k, v in inputs.items():
            env_path[k] = env_path[k] + v

        path = getattr(julia_runtime.adapter(), 'transition!')(self._chain, env_path, D_0, V_T)
        moments = {o: np.array(path['moments'][o]) - ss[o] for o in outputs}
        paths = {k: np.array(path[k]) for k in ('V', 'D') if k in internals}
        return ImpulseDict(moments, {self.name: paths}, T)

    def _impulse_linear(self, ss, inputs, outputs, Js, mode='fd', h=None):
        J = self.jacobian(self.M @ ss, self.M @ OrderedSet(inputs), self.M @ outputs, inputs.T, Js=Js,
                          mode=mode, h=h)
        return ImpulseDict((self.M.inv @ J).apply(inputs))

    def _symbol(self, ss, inputs, outputs, T, n_sample, mode='fd', h=None):
        """Symbol of this block's Jacobian on the n_sample-th roots of unity, from the fake news matrix."""
        def symbol(F):
            return evaluate_laurent(laurent_from_fake_news(np.array(F)), n_sample)

        symbols = self._per_pair('fake_news', symbol, ss, inputs, outputs, T, mode=mode, h=h)
        return symbols

    def fake_news_matrix(self, ss, inputs, outputs=None, T=None, **kwargs):
        """Fake news matrices F[o][i] for this block. See HetBlock.fake_news_matrix."""
        options = self.get_options({}, kwargs, 'jacobian')
        if options['method'] != 'sweep':
            raise ValueError(f"{self.name}: fake_news_matrix needs method='sweep', not {options['method']!r}")
        inputs = self.make_ordered_set(inputs)
        outputs, _ = self.process_outputs(ss, {}, self.make_ordered_set(outputs))
        ss, inputs, outputs = self.M.inv @ ss, self.M.inv @ inputs, self.M.inv @ outputs
        F = self._per_pair('fake_news', np.array, ss, inputs, outputs, T, mode=options['mode'], h=options['h'])
        return {self.M @ o: {self.M @ i: block for i, block in row.items()} for o, row in F.items()}

    def _per_pair(self, service, value, ss, inputs, outputs, T, **options):
        """
        Seat the chain at `ss`; return `value` of the adapter's `service` for each output-input pair.
        """
        differentiates = options.get('mode') == 'dual' or options.get('method') == 'envelope'
        if differentiates and julia_runtime.adapter().holds_python(self._chain):
            raise ValueError(f"{self.name}: mode='dual' and method='envelope' cannot differentiate through "
                             "the Python callables this chain holds; use mode='fd' with method='sweep'")
        self._seat(ss)
        reported = getattr(julia_runtime.adapter(), service)(self._chain, self._env(ss), T, list(inputs),
                                                             list(outputs), **options)
        return {o: {i: value(reported[o][i]) for i in inputs} for o in outputs}

    '''Crossing into Julia'''

    def _env(self, ss):
        return {k: ss[k] for k in self._env_fields}

    def _seat(self, ss):
        internals = ss.internals[self.name]
        getattr(julia_runtime.adapter(), 'seat!')(self._chain, internals['V'], internals['D'])
