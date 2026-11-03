"""Regenerate Tables 1-6 and the numbers quoted in the text of Section 6 from results/raw.

Writes results/tables/table{1..6}.csv, results/tables/tables.md and
results/tables/text_numbers.json. Standard deviations are population s.d. (ddof = 0).
"""
import collections
import csv
import json
import os

import numpy as np

cfg_CL = [0.01, 0.1, 1, 10]  # C grid of M3-M5 (config.C_GRID_LIN)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'results', 'raw')
OUT = os.path.join(ROOT, 'results', 'tables')
os.makedirs(OUT, exist_ok=True)

MODELS = [('rbf', 'M1: conventional RBF'), ('rbf_inv', 'M2: projected RBF'), ('lin_full', 'M3: full harmonic'),
          ('lin_red', 'M4: selected harmonic'), ('lin_hyb', 'M5: hybrid 3D')]


def ms(a):
    return float(np.mean(a)), float(np.std(a))


def write(name, header, rows):
    with open(os.path.join(OUT, name + '.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    md = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    md += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(md)


def main():
    E = {w: json.load(open(os.path.join(RAW, f'res_{w}.json'))) for w in ('E1', 'E2')}
    T3 = json.load(open(os.path.join(RAW, 'res_thm2.json')))
    R = json.load(open(os.path.join(RAW, 'res_E34.json')))
    md, txt = [], {}

    # Table 1
    rows = []
    for w, lab in (('E1', 'E1 (D4)'), ('E2', 'E2 (D3, chi_S = -1)')):
        for m, mn in MODELS:
            dim = E[w]['100'][0][m].get('dim')
            rows.append([lab, mn, dim if dim else '-'] +
                        ['%.1f ± %.1f' % ms([100 * r[m]['acc'] for r in E[w][N]]) for N in ('100', '400', '1600')])
    md.append('## Table 1\n' + write('table1', ['Series', 'Model', 'Features', 'N = 100', 'N = 400', 'N = 1600'], rows))

    # Table 2 (E2)
    rows = []
    for N in ('100', '1600'):
        for m, mn in MODELS[:4]:
            rs = E['E2'][N]
            eq = np.mean([r[m]['eq'] for r in rs])
            eqh = np.mean([r[m]['eq_h'] for r in rs]) if 'eq_h' in rs[0][m] else (eq if m == 'lin_red' else None)  # M4: b = 0
            b = np.mean([abs(r[m]['b']) for r in rs])
            fe = lambda v: '0' if v == 0 else ('%.3f' % v if v >= 1e-3 else '%.1e' % v)
            rows.append([mn.split(':')[0], N, fe(eq),
                         fe(eqh) if eqh is not None else ('0' if m == 'lin_red' else '-'),
                         '%.3f' % b if b > 0 else '0'])
    md.append('## Table 2\n' + write('table2', ['Model', 'N', 'E_eq(f)', 'E_eq^h', '|b|'], rows))

    # Table 3
    rows = [[r['N'], r['naug'], '%.1e' % r['max_abs_diff'], '%.1e' % r['rel'], '%d/%d' % (r['nsv_aug'], r['nsv_chi']),
             '%.4f' % r['agree']] for r in T3]
    md.append('## Table 3\n' + write('table3', ['N', '|S_aug|', 'max|f_aug - f_chi|', 'Relative error',
                                                'SVs (aug./proj.)', 'sign agreement'], rows))

    # Table 4
    a = collections.defaultdict(list)
    for r in R['E3a']: a[r['N']].append(r)
    rows = []
    for N in sorted(a):
        rs = a[N]
        ok = np.mean([x['b9_low'] and x['b9_up'] and x['b9_wr'] and x['b10'] for x in rs])
        rows.append([N, '%.4f' % np.mean([x['gamma'] for x in rs]), '%.4f' % np.mean([x['dh'] / 2 for x in rs]),
                     '%.4f' % np.mean([x['DN'] for x in rs]), '%.5f' % np.mean([x['wth'] for x in rs]), '%.0f%%' % (100 * ok)])
    md.append('## Table 4\n' + write('table4', ['N', 'gamma_N', 'd_hat/2', 'D_N', '||w_theta||', 'bounds (9) satisfied'], rows))
    txt['E3a_all_bounds_satisfied'] = int(sum(x['b9_low'] and x['b9_up'] and x['b9_wr'] and x['b10'] for x in R['E3a']))
    txt['E3a_runs'] = len(R['E3a'])

    # Table 5
    rows = [['(%.2f, %.2f)' % (r['phi1'], r['phi2']), r['n'], r['lam'], '%.5f' % r['gamma_thm'], '%.5f' % r['gamma_svm'],
             '%.5f' % r['phistar_thm'], '%.5f' % r['phistar_svm'], '%.1e' % r['w_r']] for r in R['E3c']]
    md.append('## Table 5\n' + write('table5', ['(phi1, phi2)', 'n', 'lambda', 'gamma_th', 'gamma_num', 'phi*_th',
                                                'phi*_num', 'w_r'], rows))

    # Table 6
    c = collections.defaultdict(list)
    for r in R['E4c']: c[(r['N'], r['noise'])].append(r)
    rows = []
    for (N, nz) in sorted(c):
        rs = c[(N, nz)]
        rows.append([N, nz] + ['%.4f ± %.4f' % ms([x[k] for x in rs]) for k in ('svm_lam0.1', 'svm_lam1.0', 'kasa_all', 'kasa_outer')])
    md.append('## Table 6\n' + write('table6', ['N', 'sigma_n', 'SVM, lambda = 0.1', 'SVM, lambda = 1', 'Kasa, all points',
                                                'Kasa, outer class'], rows))
    txt['E4c_negative_radii_total'] = int(sum(r['n_negative_radii'] for r in R['E4c']))
    txt['E4c_negative_radii_runs'] = int(sum(r['n_negative_radii'] > 0 for r in R['E4c']))

    # numbers quoted in the text
    for w in ('E1', 'E2'):
        for N in ('100', '400', '1600'):
            for m, _ in MODELS:
                rs = E[w][N]
                txt[f'{w}_{N}_{m}_time_mean_s'] = float(np.mean([r[m]['time'] for r in rs]))
                txt[f'{w}_{N}_{m}_time_sd_s'] = float(np.std([r[m]['time'] for r in rs]))
                txt[f'{w}_{N}_{m}_time_features_mean_s'] = float(np.mean([r[m]['time_features'] for r in rs]))
                txt[f'{w}_{N}_{m}_conv_warnings'] = int(sum(r[m]['conv_warnings'] for r in rs))
                txt[f'{w}_{N}_{m}_C_mode'] = collections.Counter(str(r[m]['C']) for r in rs).most_common(1)[0][0]
    lr = [r['lin_red'] for N in ('100', '400', '1600') for r in E['E2'][N]]
    txt['E2_M4_liblinear_fits_total'] = len(lr) * (len(cfg_CL) * 5 + 1)
    txt['E2_M4_liblinear_iteration_limit_warnings'] = int(sum(x['conv_warnings'] for x in lr))
    txt['E2_M4_final_fits_at_limit'] = int(sum(x['n_iter'] >= 20000 for x in lr))
    txt['E2_M4_final_fits'] = len(lr)
    txt['libsvm_convergence_warnings'] = int(sum(r[m]['conv_warnings'] for w in ('E1', 'E2') for N in E[w] for r in E[w][N]
                                                 for m in r if r[m]['solver'] == 'LIBSVM'))
    txt['E1_1600_time_ratio_M3_over_M4'] = txt['E1_1600_lin_full_time_mean_s'] / txt['E1_1600_lin_red_time_mean_s']
    b = R['E3b']
    txt['E3b_lam_c'] = b['lam_c']
    txt['E3b_max_dev_from_formula'] = max(abs(r['gamma_svm'] - (r['gamma_mid'] if r['regime'] else r['gamma_hyp'])) for r in b['rows'])
    txt['E3b_max_dev_subthreshold'] = max(abs(r['gamma_svm'] - r['gamma_hyp']) for r in b['rows'] if not r['regime'])
    txt['E3b_max_dev_regime'] = max(abs(r['gamma_svm'] - r['gamma_mid']) for r in b['rows'] if r['regime'])
    txt['E3b_max_angle_deg_in_regime'] = max(r['angle_deg'] for r in b['rows'] if r['regime'])
    e = R['E4a']
    txt['E4a_eps_hybrid'] = e['eps_hybrid']; txt['E4a_eps_radial'] = e['eps_radial']
    txt['E4a_last_sep_hybrid'] = max(r['eps'] for r in e['rows'] if r['hybrid'])
    txt['E4a_first_nonsep_hybrid'] = min(r['eps'] for r in e['rows'] if not r['hybrid'])
    txt['E4a_last_sep_radial'] = max(r['eps'] for r in e['rows'] if r['radial'])
    txt['E4a_first_nonsep_radial'] = min(r['eps'] for r in e['rows'] if not r['radial'])
    e = R['E4b']
    rows4b = sorted(e['rows'], key=lambda r: r['lam'])
    txt['E4b_lam_min_eq18'] = e['lam_min']
    txt['E4b_smallest_lam_exact'] = min(r['lam'] for r in rows4b if r['err'] < 1e-6)
    txt['E4b_largest_lam_failing'] = max(r['lam'] for r in rows4b if r['err'] >= 1e-6)
    txt['E4b_err_below_failing'] = [(r['lam'], r['err']) for r in rows4b if r['err'] >= 1e-6]
    json.dump(txt, open(os.path.join(OUT, 'text_numbers.json'), 'w'), indent=1)
    open(os.path.join(OUT, 'tables.md'), 'w').write('\n\n'.join(md) + '\n')
    print('\n\n'.join(md))


if __name__ == '__main__':
    main()
