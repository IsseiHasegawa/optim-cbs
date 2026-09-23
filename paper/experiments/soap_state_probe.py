"""CPU probes of pinned author SOAP and KL-SOAP implementations.

The author sources are preserved verbatim in results/soap_sources.json. The only
source transformation removes KL's torch.compile decorators for eager CPU runs.
Weights stay fixed while synthetic gradients build optimizer state. This is a
finite-history local experiment, not a neural-network training experiment.
"""

import argparse
import contextlib
import copy
import hashlib
import io
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr
from scipy.stats import binom


SOURCE_PATH = Path(__file__).parent / 'results' / 'soap_sources.json'
EXPECTED_SHA = {
    'soap': '9e9021335ad02371584622fa256e73fe75f3eb74446a8d8a216e956534148f6b',
    'klsoap': '442d743e516f7ed453e60d0502460ffdc744b8e1708dbdac56d4aef0929a9c1a',
}
_CLASSES = None


def author_classes():
    global _CLASSES
    if _CLASSES is None:
        sources = json.loads(SOURCE_PATH.read_text())
        _CLASSES = {}
        for method, record in sources.items():
            source = record['source']
            actual = hashlib.sha256(source.encode()).hexdigest()
            if actual != EXPECTED_SHA[method]:
                raise RuntimeError(f'Unexpected {method} source hash: {actual}')
            source = source.replace('    @torch.compile\n', '')
            namespace = {'__name__': f'pinned_author_{method}'}
            exec(compile(source, record['url'], 'exec'), namespace)
            _CLASSES[method] = namespace['SOAP' if method == 'soap' else 'KLOpt']
    return _CLASSES


def make_optimizer(method, parameter, betas=(0.9, 0.98), frequency=10, eps=1e-8):
    """An unmodified author step, with explicit FP32, zero-WD probe settings."""
    common = dict(lr=1.0, betas=betas, eps=eps, weight_decay=0.0,
                  precondition_frequency=frequency, normalize_grads=False)
    if method == 'klsoap':
        common.update(using_klsoap=True, cast_dtype=torch.float32,
                      using_clamping=True, using_damping=False, init_factor=0.1)
    with contextlib.redirect_stdout(io.StringIO()):
        return author_classes()[method]([parameter], **common)


@torch.no_grad()
def author_step(parameter, optimizer, gradient):
    """Apply the actual step at zero weights; return the applied -displacement."""
    parameter.zero_()
    parameter.grad = torch.as_tensor(gradient, dtype=torch.float32).clone()
    optimizer.step()
    return -parameter.detach().clone()


def build_state(method, gradients, betas=(0.9, 0.98), frequency=10, eps=1e-8):
    gradients = torch.as_tensor(gradients, dtype=torch.float32)
    parameter = torch.nn.Parameter(torch.zeros_like(gradients[0]))
    optimizer = make_optimizer(method, parameter, betas, frequency, eps)
    for grad in gradients:
        author_step(parameter, optimizer, grad)
    return copy.deepcopy(optimizer.state[parameter])


def probe_updates(method, state, gradient_batch, betas=(0.9, 0.98), frequency=10, eps=1e-8):
    """Independent current-batch probes, restoring the pre-update state each time.

    Current gradients update m/v before producing the step. The author basis
    updates occur after that step's direction has been computed. No state is
    shared between probes, and no current-gradient-dependent operation is omitted.
    """
    gradients = torch.as_tensor(gradient_batch, dtype=torch.float32)
    parameter = torch.nn.Parameter(torch.zeros_like(gradients[0]))
    optimizer = make_optimizer(method, parameter, betas, frequency, eps)
    updates = []
    for gradient in gradients:
        optimizer.state[parameter] = copy.deepcopy(state)
        updates.append(author_step(parameter, optimizer, gradient).numpy())
    return np.asarray(updates, dtype=np.float64)


def rotation(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def cases():
    g = np.diag([1.0, 0.2])
    total = 16.0 * np.square(g).sum()
    definitions = []
    for name, proportions in [('strong_axis_noise', [0.99, 0.01]),
                              ('weak_axis_noise', [0.01, 0.99])]:
        modes = np.zeros((2, 2, 2))
        modes[0, 0, 0] = np.sqrt(total * proportions[0])
        modes[1, 1, 1] = np.sqrt(total * proportions[1])
        definitions.append(dict(name=name, g=g.copy(), modes=modes,
                                closure_variances=total*np.array(proportions)))
    # Equivariance control: rotate signal and noise together, preserving spectra.
    left, right = rotation(0.45), rotation(-0.25)
    base = definitions[0]
    definitions.append(dict(name='rotated_strong_axis_noise', g=left@g@right.T,
                            modes=np.asarray([left@m@right.T for m in base['modes']]),
                            closure_variances=base['closure_variances'].copy()))
    # A deliberately non-diagonal control. It is not fitted by the two-coordinate
    # population closure; zero-signal noisy coordinates can invalidate its limit.
    modes = np.zeros((3, 2, 2))
    modes[0, 0, 1] = np.sqrt(total * 0.495)
    modes[1, 1, 0] = np.sqrt(total * 0.495)
    modes[2, 0, 0] = np.sqrt(total * 0.01)
    definitions.append(dict(name='offdiagonal_noise', g=g.copy(), modes=modes,
                            closure_variances=None))
    # SOAP-specific noise-only-coordinate floor: both Gram factors are exactly
    # scalar I, so the eigenbases stay fixed, while off-diagonal m/sqrt(v)
    # is invariant to noise amplitude when epsilon is negligible.
    definitions.append(dict(name='skew_noise_floor', g=np.eye(2),
                            modes=np.array([[[0.,-8.],[8.,0.]]]),
                            closure_variances=None))
    # Every stochastic gradient is a strictly positive multiple of I. Thus sign
    # and exact spectral have exactly zero update noise at every batch size.
    # Batch means are generated from the exact binomial count, never Gaussianized.
    definitions.append(dict(name='positive_amplitude', g=np.eye(2),
                            modes=np.array([np.eye(2)*np.sqrt(80.19)]),
                            sampler='positive_amplitude',closure_variances=None))
    definitions.append(dict(name='near_zero_skew_mean', g=np.array([[1.,-.05],[.05,1.]]),
                            modes=np.array([[[0.,-8.],[8.,0.]]]),
                            closure_variances=None, optional=True))
    return definitions


def gradients(g, modes, standard_noise, batch, sampler=None):
    if sampler=='positive_amplitude':
        counts=binom.ppf(ndtr(standard_noise[...,0]),batch,.01)
        if not np.all(np.isfinite(counts)&(counts>=0)&(counts<=batch)&(counts==np.floor(counts))):
            raise FloatingPointError('Binomial quantile returned an invalid count')
        amplitude=.1+90*counts/batch
        return amplitude[...,None,None]*g
    return g + np.einsum('...k,kij->...ij', standard_noise, modes) / np.sqrt(batch)


def progress(g, updates):
    values = np.asarray(updates, dtype=np.float64).reshape(-1, *g.shape)
    alignment = float(np.einsum('ij,nij->n', g, values).mean())
    energy = float(np.square(values).sum(axis=(1, 2)).mean())
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError('Nonpositive or nonfinite update energy')
    return dict(D=max(alignment, 0.0)**2/(2*energy), alignment=alignment,
                energy=energy, eta=max(alignment, 0.0)/energy)


def population_closure(variances, batches, beta1=0.9):
    """Stationary population-v, fixed-basis closure, distinct from author steps."""
    if variances is None:
        return None
    mu = np.array([1.0, 0.2])
    kappa = (1-beta1)/(1+beta1)
    dinf = np.abs(mu).sum()**2/4
    out = []
    for batch in batches:
        denominator_sq = mu**2 + variances/batch
        alignment = np.sum(mu**2/np.sqrt(denominator_sq))
        energy = np.sum((mu**2+kappa*variances/batch)/denominator_sq)
        value = alignment**2/(2*energy)
        out.append(dict(batch=batch, D=float(value), Dinf=float(dinf), ratio=float(value/dinf)))
    r = variances/mu**2
    c = float(np.sum(np.abs(mu)/np.abs(mu).sum()*r)-(1-kappa)*np.mean(r))
    return dict(assumptions='fixed diagonal basis; population v; stationary first EMA; epsilon zero',
                kappa=kappa, coefficient=c, curves=out)


def seeded_case(case, method, seed, batches, history, histories, current_replicates, betas,
                eps=1e-8, frequency=10):
    rng = np.random.default_rng(seed)
    g, modes = case['g'], case['modes']
    sampler=case.get('sampler')
    standard_history = rng.normal(size=(histories, history, len(modes)))
    standard_current = rng.normal(size=(histories, current_replicates, len(modes)))
    reference_state = build_state(method, np.repeat(g[None], history, axis=0), betas, frequency, eps)
    u_reference = probe_updates(method, reference_state, g[None], betas, frequency, eps)
    dinf_replay = progress(g, u_reference)['D']
    fixed_states = [build_state(method, gradients(g, modes, x, 32, sampler), betas, frequency, eps)
                    for x in standard_history]
    fixed_noiseless = np.concatenate([probe_updates(method, st, g[None], betas, frequency, eps)
                                     for st in fixed_states])
    dinf_fixed = progress(g, fixed_noiseless)['D']
    records = []
    for batch in batches:
        current = gradients(g, modes, standard_current, batch, sampler)
        replay_states = [build_state(method, gradients(g, modes, x, batch, sampler), betas, frequency, eps)
                         for x in standard_history]
        for mode, states, reference in [('batch_coupled_history', replay_states, dinf_replay),
                                       ('fixed_history_B32', fixed_states, dinf_fixed)]:
            updates = np.asarray([probe_updates(method, st, cur, betas, frequency, eps)
                                  for st, cur in zip(states, current)])
            measured = progress(g, updates)
            history_means = updates.mean(axis=1).reshape(histories, -1)
            within = float(np.var(updates.reshape(histories, current_replicates, -1),
                                  axis=1, ddof=1).sum(axis=1).mean())
            between = float(np.var(history_means, axis=0, ddof=1).sum()-within/current_replicates)
            mean_update = updates.mean(axis=(0, 1))
            total = within+between
            records.append(dict(case=case['name'], method=method, seed=seed, mode=mode,
                                batch=batch, D_reference=reference, ratio=measured['D']/reference,
                                reference_kind='noiseless_history_anchor' if mode=='batch_coupled_history'
                                else 'fixed_history_current_noise_free_limit',
                                within_history_variance=within, between_history_variance=between,
                                history_share=between/total if total>0 else None,
                                update_gns=batch*total/float(np.square(mean_update).sum()),
                                **measured))
    # Actual sign and exact spectral baseline maps, with an independently larger
    # vectorized MC budget. They have no state or EMA and are labelled accordingly.
    return records


def baseline_case(case, seed, batches, samples):
    rng = np.random.default_rng(seed+100000)
    noise = rng.normal(size=(samples, len(case['modes'])))
    g = case['g']
    out = []
    for batch in batches:
        values = gradients(g, case['modes'], noise, batch, case.get('sampler'))
        u, _, vh = np.linalg.svd(values, full_matrices=False)
        u0, _, vh0 = np.linalg.svd(g, full_matrices=False)
        for method, updates, reference in [('sign_stateless', np.sign(values), np.sign(g)[None]),
                                           ('spectral_exact_stateless', u@vh, (u0@vh0)[None])]:
            measured = progress(g, updates)
            dinf = progress(g, reference)['D']
            out.append(dict(case=case['name'], method=method, seed=seed, batch=batch,
                            mode='stateless', D_reference=dinf, ratio=measured['D']/dinf,
                            reference_kind='noiseless_update_anchor', **measured))
    return out


def summarize(records, batches):
    groups = sorted(set((r['case'], r['method'], r['mode']) for r in records))
    out = []
    for case, method, mode in groups:
        curves = []
        for batch in batches:
            rows = [r for r in records if (r['case'],r['method'],r['mode'],r['batch']) ==
                    (case,method,mode,batch)]
            ratios = [r['ratio'] for r in rows]
            curves.append(dict(batch=batch, ratio_mean=float(np.mean(ratios)),
                               ratio_seed_sd=float(np.std(ratios, ddof=1)) if len(rows)>1 else None,
                               D_mean=float(np.mean([r['D'] for r in rows])),
                               D_reference_mean=float(np.mean([r['D_reference'] for r in rows])),
                               reference_kind=rows[0]['reference_kind']))
        crossings = [i for i,c in enumerate(curves) if c['ratio_mean']>=0.9]
        first = crossings[0] if crossings else None
        decreasing = any(curves[i+1]['ratio_mean']<curves[i]['ratio_mean']-.03
                         for i in range(len(curves)-1))
        out.append(dict(case=case, method=method, mode=mode, curves=curves,
                        first_grid_B90=batches[first] if first is not None else None,
                        crossing_bracket=[batches[first-1] if first else 0,batches[first]]
                        if first is not None else [batches[-1],None],
                        ratio_above_one=any(c['ratio_mean']>1.03 for c in curves),
                        decreases_by_more_than_0_03=decreasing,
                        warning='coarse-grid first crossing, not a confidence interval or monotone CBS fit'))
    return out


def current_v_control(method, beta2, samples=2048, seed=123):
    """Constructed-state derivative test, using actual author steps for a subset.

    Q=I, m=G=ones, v=ones is prescribed, not claimed to be a learned state.
    The vectorized formula includes the actual current-gradient v update and is
    checked against author step outputs. Bias-correction scalars are removed only
    in the equality check, because optimized D is invariant to them.
    """
    beta1 = .9
    betas = (beta1,beta2)
    g = np.ones((2,2))
    state = build_state(method, np.repeat(g[None], 12, axis=0), betas)
    state['Q'] = [torch.eye(2),torch.eye(2)]
    state['exp_avg'] = torch.ones((2,2))
    state['exp_avg_sq'] = torch.ones((2,2))
    state['step'] = 11
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(samples,2,2))*4
    rows = []
    max_relative_difference = 0.
    for batch in [64,256,1024,4096]:
        x = g+noise/np.sqrt(batch)
        update = (beta1*g+(1-beta1)*x)/np.sqrt(beta2*g*g+(1-beta2)*x*x)
        author = probe_updates(method,state,x[:32],betas)
        scale = float(np.sum(author*update[:32])/np.square(update[:32]).sum())
        mismatch = float(np.max(np.abs(author-scale*update[:32])))
        max_relative_difference=max(max_relative_difference,mismatch/max(abs(scale),1e-30))
        result=progress(g,update)
        ratio=result['D']/progress(g,g[None])['D']
        rows.append(dict(batch=batch,ratio=ratio,scaled_deficit=batch*(1-ratio)))
    return dict(method=method,beta1=beta1,beta2=beta2,
                state='prescribed Q=I,m=G=ones,v=ones; not learned',
                MC='vectorized exact current-m/current-v formula, author checked on 32 draws at each B',
                expected_leading_coefficient=(beta2-beta1)**2*16,
                fixed_v_counterfactual_coefficient=(1-beta1)**2*16,
                max_author_relative_difference=max_relative_difference,curves=rows)


def joint_memory_control(samples=32768, horizon=96, seeds=(17,29,43)):
    """Exact positive-amplitude fixed-basis branch, with author-step checks.

    This explicitly labelled scalar reduction gives enough histories to measure
    the 1/B coefficient. It does not replace the main learned-basis experiment.
    """
    beta1,beta2=.9,.98
    lags=np.arange(horizon-1,-1,-1,dtype=np.float64)
    raw1=(1-beta1)*beta1**lags
    raw2=(1-beta2)*beta2**lags
    w1=raw1/raw1.sum()
    w2=raw2/raw2.sum()
    finite_coefficient=float(80.19*np.square(w1-w2).sum())
    k1=(1-beta1)/(1+beta1)
    k2=(1-beta2)/(1+beta2)
    cross=(1-beta1)*(1-beta2)/(1-beta1*beta2)
    stationary_coefficient=80.19*(k1+k2-2*cross)
    rows=[]
    checks=[]
    for seed in seeds:
        rng=np.random.default_rng(seed+200000)
        for batch in [64,256,1024,4096,16384]:
            amplitude=.1+90*rng.binomial(batch,.01,size=(samples,horizon))/batch
            # Explicit reductions avoid spurious FP-status warnings observed in
            # the local NumPy/BLAS matmul path for these bounded positive arrays.
            m=np.einsum('ij,j->i',amplitude,w1,optimize=False)
            v=np.einsum('ij,j->i',np.square(amplitude),w2,optimize=False)
            z=m/np.sqrt(v)
            ratio=float(z.mean()**2/np.square(z).mean())
            rows.append(dict(seed=seed,batch=batch,ratio=ratio,
                             scaled_deficit=batch*(1-ratio)))
            if seed==seeds[0] and batch in [64,4096]:
                for method in ['soap','klsoap']:
                    actual=[]
                    for sample in amplitude[:16]:
                        history=np.concatenate([np.eye(2)[None],
                                                sample[:-1,None,None]*np.eye(2)[None]],axis=0)
                        state=build_state(method,history,frequency=100000)
                        update=probe_updates(method,state,sample[-1: ,None,None]*np.eye(2)[None],
                                             frequency=100000)[0]
                        actual.append(float(np.trace(update)/2))
                    actual=np.asarray(actual)
                    factor=float(np.dot(actual,z[:16])/np.dot(z[:16],z[:16]))
                    relative=float(np.max(np.abs(actual-factor*z[:16]))/abs(factor))
                    if relative>2e-5:
                        raise AssertionError('Joint-memory scalar reduction disagrees with author steps')
                    checks.append(dict(method=method,batch=batch,draws=16,
                                       max_error_after_common_scalar=relative))
    return dict(scope='Exact scalar reduction of fixed-basis SOAP/KL-SOAP with joint finite m/v history; author steps checked on subsets.',
                samples_per_seed=samples,seeds=list(seeds),horizon_updates=horizon,
                betas=[beta1,beta2],amplitude_distribution={'.1':.99,'90.1':.01},
                finite_horizon_coefficient=finite_coefficient,
                stationary_joint_coefficient=stationary_coefficient,
                stationary_population_v_only_coefficient=80.19*k1,
                author_checks=checks,rows=rows,
                curves=[dict(batch=batch,scaled_deficit_mean=float(np.mean([r['scaled_deficit'] for r in rows if r['batch']==batch])),
                             scaled_deficit_seed_sd=float(np.std([r['scaled_deficit'] for r in rows if r['batch']==batch],ddof=1)))
                        for batch in [64,256,1024,4096,16384]])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--histories',type=int,default=24)
    parser.add_argument('--history',type=int,default=96)
    parser.add_argument('--replicates',type=int,default=4)
    parser.add_argument('--seeds',type=int,nargs='+',default=[17,29,43])
    parser.add_argument('--eps',type=float,default=1e-8)
    parser.add_argument('--frequency',type=int,default=10)
    parser.add_argument('--beta1',type=float,default=.9)
    parser.add_argument('--beta2',type=float,default=.98)
    parser.add_argument('--joint-memory-only',action='store_true')
    parser.add_argument('--cases',nargs='+',default=None)
    parser.add_argument('--batches',type=int,nargs='+',default=[1,4,16,64,256,1024])
    parser.add_argument('--output',type=Path,default=Path('experiments/results/soap_state_probe.json'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    start=time.time()
    if args.joint_memory_only:
        result=joint_memory_control()
        result.update(elapsed_seconds=time.time()-start,
                      source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps(result,indent=2))
        return
    records=[]
    selected=[c for c in cases() if (not c.get('optional',False) if args.cases is None else c['name'] in args.cases)]
    for case in selected:
        for seed in args.seeds:
            for method in ['soap','klsoap']:
                records.extend(seeded_case(case,method,seed,args.batches,args.history,
                                           args.histories,args.replicates,(args.beta1,args.beta2),
                                           args.eps,args.frequency))
                print(f"{case['name']} {seed} {method}: {time.time()-start:.1f}s",flush=True)
            records.extend(baseline_case(case,seed,args.batches,65536))
    controls=[current_v_control(method,beta2,samples=131072)
              for method in ['soap','klsoap'] for beta2 in [.9,.98]]
    if any(c['max_author_relative_difference']>2e-5 for c in controls):
        raise AssertionError('Current-v formula failed its author-step equivalence check')
    sources=json.loads(SOURCE_PATH.read_text())
    result=dict(scope='Actual pinned SOAP/KL-SOAP steps at fixed weights with finite synthetic histories; no neural-network training.',
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                author_sources={k:dict(url=v['url'],commit=v['commit'],sha256=EXPECTED_SHA[k])
                                for k,v in sources.items()},
                source_transformation='Remove KL @torch.compile decorators only; eager mathematical operations unchanged.',
                environment=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
                                 device='CPU',dtype='FP32 author steps; FP64 statistics',threads=1),
                config=dict(history=args.history,histories=args.histories,current_replicates=args.replicates,
                            seeds=args.seeds,batches=args.batches,betas=[args.beta1,args.beta2],basis_frequency=args.frequency,
                            epsilon=args.eps,weight_decay=0),
                estimands=dict(batch_coupled_history='All finite history and current gradients use B; reference is deterministic mean history of equal length, not an empirically established B-infinity limit.',
                               fixed_history_B32='History distribution held at B=32; reference averages noiseless current updates across that fixed history ensemble.',
                               zero_signal_warning='For sign at zero-mean noisy coordinates, the noiseless anchor differs from the finite-B limiting update distribution. For SOAP at epsilon=0 the limits can also differ; positive epsilon can restore a limit only at far larger B.',
                               denominator='Expectations precede scalar LR optimization; quadratic Hessian I; actual applied parameter displacement.'),
                cases=[dict(name=c['name'],g=c['g'].tolist(),noise_modes=c['modes'].tolist(),
                            sampler=c.get('sampler','Gaussian exact batch mean'),
                            raw_gns=float(np.square(c['modes']).sum()/np.square(c['g']).sum()),
                            population_closure=population_closure(c['closure_variances'],args.batches,args.beta1)) for c in selected],
                records=records,summary=summarize(records,args.batches),current_v_controls=controls,
                elapsed_seconds=time.time()-start)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(output=str(args.output),elapsed_seconds=result['elapsed_seconds'],
                          summary=[{k:r[k] for k in ['case','method','mode','first_grid_B90','ratio_above_one']}
                                   for r in result['summary']]),indent=2))


if __name__=='__main__':
    main()
