% WP5 second-software cross-check in MATLAB (a cross-check, not an independent review).
% Re-implements from the saved predictions, without calling the Python code: Macro F1, macro AUROC, NLL, Brier and
% top-label ECE (WP4 definitions); per-fold validation selection (highest val Macro F1, ties by val NLL, then grid
% order); prior adjustment with tau selection; paired contrasts; per-cohort summaries; and a patient-blocked percentile
% bootstrap (B = 2000) drawn with MATLAB's own RNG, so its intervals differ from numpy's by Monte Carlo error only.
% Then compares everything with revizyon_v22/results/wp5_revision/summary/*.csv.
% With setenv('WP5_EXCL_DUP','1'): post hoc sensitivity run for the two Chapman cohorts only. Records whose 50-feature
% vector occurs more than once within the cohort (duplicate recordings, found here from the feature CSV) are removed
% from test scoring after model assembly; results are compared with results/wp5_revision/sensitivity_chapman_dup/
% (scope 'excl_dup') and written with the prefix dup_.
%
% Inputs : .npy copies made by prep_npy.sh, in getenv('WP5_NPY_DIR') (default fullfile(tempdir, 'wp5_npy')).
% Reads  : revizyon_v22/results/wp5_revision/summary/ (Python outputs, read only).
% Writes : revizyon_v22/results/wp5_revision/matlab_crosscheck/ only:
%          wp5_matlab_crosscheck.csv (one row per check), run_info.json, m_models.csv, m_contrasts.csv,
%          m_summary.csv, m_teacher.csv, m_selected.csv.
HERE = fileparts(mfilename('fullpath'));
V22 = fileparts(fileparts(HERE));
S = getenv('WP5_NPY_DIR'); if isempty(S), S = fullfile(tempdir, 'wp5_npy'); end
assert(isfolder(S), 'run prep_npy.sh first (WP5_NPY_DIR = %s)', S);
SUM = fullfile(V22, 'results', 'wp5_revision', 'summary');
OUTD = fullfile(V22, 'results', 'wp5_revision', 'matlab_crosscheck');
if ~exist(OUTD, 'dir'), mkdir(OUTD); end
K = 5; B = 2000; TAUS = [0 0.25 0.5 0.75 1 1.25 1.5];
EPS = {'0.05','0.10','0.15','0.20','0.25','0.30'};
DG = {}; for a = {'0.25','0.50','0.75','1.00'}, for t = {'1','2','4'}, DG{end+1} = ['a' a{1} '_T' t{1}]; end, end %#ok<SAGROW>
fams = {'S','D','EM','Dxgb','EMxgb','Dshuf','Dcmean'};
cohorts = {'ptbxl_quota5000','ptbxl_natural5000','chapman_quota5000','ptbxl_natural15160','chapman_natural'};
SUM0 = SUM; FM = 'wp5_models_per_seed.csv'; FC = 'wp5_contrasts_per_seed.csv'; FS = 'wp5_contrasts_summary.csv'; PFX = '';
EXCL = strcmp(getenv('WP5_EXCL_DUP'), '1');
if EXCL
  cohorts = {'chapman_quota5000','chapman_natural'}; PFX = 'dup_';
  SUM = fullfile(V22, 'results', 'wp5_revision', 'sensitivity_chapman_dup');
  FM = 'models_per_seed.csv'; FC = 'contrasts_per_seed.csv'; FS = 'contrasts_summary.csv';
  SUF = {'pr_int','qrs_dur','qt_int','qtc_frid','tpte_int','p_amp','q_amp','r_amp','s_amp','t_amp','j_amp', ...
         'st60_amp','st_slope','rr_mean','rr_sdnn','rr_rmssd','rr_pnn50','rr_ent','pow_05_5hz','pow_5_15hz', ...
         'pow_15_40hz','spec_ent','zcr','rms','kurtosis'};
  ftab = readtable(fullfile(V22, 'data_v2', 'chapman_eligible_features_v2.csv'), 'TextType', 'string');
  FX = ftab{:, [strcat('L1_', SUF), strcat('L2_', SUF)]};
end
NEXCL = {};
CON = {'mlp','D_tuned','S_tuned'; 'mlp','D_tuned','EM_tuned'; 'mlp','D_tuned','H';
       'mlp','Dxgb_tuned','S_tuned'; 'mlp','Dxgb_tuned','EMxgb_tuned'; 'mlp','D_tuned','Dxgb_tuned';
       'mlp','D_tuned','Dshuf_tuned'; 'mlp','D_tuned','Dcmean_tuned';
       'mlp','D_tuned','H_prior'; 'mlp','D_tuned','Hw'; 'mlp','D_tuned_prior','H_prior'};
for r = 0:2, for ab = {{'D_tuned','S_tuned'},{'D_tuned','EM_tuned'},{'D_tuned','H'}}
    CON(end+1,:) = {sprintf('tmlp_r%d',r), ab{1}{1}, ab{1}{2}}; end, end %#ok<SAGROW>

M = {}; C = {}; SEL = {}; T = {}; RA = {};
tic
for ci = 1:numel(cohorts)
  coh = cohorts{ci}; d = dir(fullfile(S, coh, 'wp5_seed*_mlp'));
  seeds = sort(cellfun(@(s) sscanf(s, 'wp5_seed%d_mlp'), {d.name}));
  for seed = seeds
    w3 = fullfile(S, coh, sprintf('wp3_seed%d_mlp', seed)); tz = fullfile(S, coh, sprintf('wp3_seed%d_teacher', seed));
    y = double(npy(fullfile(w3,'y.npy'))) + 1; fold = double(npy(fullfile(w3,'fold.npy')));
    grp = readlines(fullfile(w3,'group.txt')); grp = grp(strlength(grp) > 0);
    assert(numel(grp) == numel(y) && all(ismember(unique(fold), 1:5)));
    yv = cell(1,5); prior = cell(1,5); str = cell(1,5);
    for f = 1:5
      sv = double(npy(fullfile(tz, sprintf('f%d_s_val.npy', f)))) + 1; yv{f} = y(sv);
      str{f} = double(npy(fullfile(tz, sprintf('f%d_s_tr.npy', f)))) + 1;
      prior{f} = accumarray(y(str{f}), 1, [K 1])' / numel(str{f});
      te = double(npy(fullfile(tz, sprintf('f%d_te.npy', f)))) + 1;
      assert(all(fold(te) == f) && nnz(fold == f) == numel(te), 'fold/test index mismatch');
    end
    models = struct();  % models.(learner).(name) = n x K
    models.teacher.TabPFN_ref = double(npy(fullfile(w3,'teacher_tabpfn.npy')));
    m5 = fullfile(S, coh, sprintf('wp5_seed%d_mlp', seed));
    assert(isequal(double(npy(fullfile(m5,'y.npy'))) + 1, y), 'WP5/WP3 y mismatch');
    tst = @(dd, a) double(npy(fullfile(dd, ['test_' a '.npy'])));
    val = @(dd, f, a) double(npy(fullfile(dd, sprintf('val_f%d_%s.npy', f, a))));
    mlp = struct('H', tst(m5,'mlp_H'), 'Hw', tst(m5,'mlp_Hw'), 'D_fixed', tst(m5,'mlp_D_a0.50_T1'), 'S_fixed', tst(m5,'mlp_S_e0.15'));
    ch = struct();
    for k = 1:numel(fams)
      fam = fams{k};
      if strcmp(fam,'S'), cands = strcat('mlp_S_e', EPS); else, cands = strcat(['mlp_' fam '_'], DG); end
      [mlp.([fam '_tuned']), ch.(fam)] = assemble(m5, cands, fold, yv, tst, val, K);
      SEL(end+1,:) = {coh, seed, 'mlp', fam, ch.(fam)}; %#ok<SAGROW>
    end
    [mlp.H_prior, tauH] = withprior(fold, @(f) val(m5,f,'mlp_H'), mlp.H, yv, prior, TAUS, K);
    [mlp.Hw_prior, ~] = withprior(fold, @(f) val(m5,f,'mlp_Hw'), mlp.Hw, yv, prior, TAUS, K);
    [mlp.D_tuned_prior, tauD] = withprior(fold, @(f) val(m5,f,ch.D{f}), mlp.D_tuned, yv, prior, TAUS, K);
    SEL(end+1,:) = {coh, seed, 'mlp', 'tau_H_prior', num2cell(tauH)}; SEL(end+1,:) = {coh, seed, 'mlp', 'tau_D_prior', num2cell(tauD)}; %#ok<SAGROW>
    models.mlp = mlp;
    x5 = fullfile(S, coh, sprintf('wp5_seed%d_xgb', seed));
    if exist(x5, 'dir')
      arms = npy(fullfile(x5, 'arms.npy'));
      xg = struct('xgb_H', tst(x5,'xgb_H'), 'xgb_Hw', tst(x5,'xgb_Hw'));
      [xg.xgb_H_prior, ~] = withprior(fold, @(f) val(x5,f,'xgb_H'), xg.xgb_H, yv, prior, TAUS, K);
      fx = {'xgb_tuned','xgbgrid_'; 'lr_tuned','lr_C'; 'rf_tuned','rf_leaf'};
      for k = 1:3
        cands = arms(startsWith(arms, fx{k,2}));
        [xg.(fx{k,1}), chx] = assemble(x5, cands, fold, yv, tst, val, K);
        SEL(end+1,:) = {coh, seed, 'baselines', fx{k,1}, chx}; %#ok<SAGROW>
      end
      for a = {'H','S_e0.15','D_a0.50_T1'}
        xg.(matlab.lang.makeValidName(['xgbsmall_' a{1}])) = tst(x5, ['xgbsmall_' a{1}]);
      end
      models.baselines = xg;
      xt = fullfile(S, coh, sprintf('wp5_seed%d_xgbteacher', seed));
      for f = 1:5
        yt = y(str{f});
        qx = double(npy(fullfile(xt, sprintf('f%d_xgbteacher_inner_oof.npy', f))));
        qt = double(npy(fullfile(tz, sprintf('f%d_teacher_inner_oof.npy', f))));
        T(end+1,:) = {coh, seed, f, mf1(yt, am(qx), K), mf1(yt, am(qt), K)}; %#ok<SAGROW>
      end
    end
    t5 = fullfile(S, coh, sprintf('wp5_seed%d_mlptuned', seed));
    if exist(t5, 'dir')
      for r = 0:2
        p = sprintf('tmlp_r%d_', r); g = struct('H', tst(t5, [p 'H']));
        fl = {'S', strcat([p 'S_e'], EPS); 'D', strcat([p 'D_'], DG); 'EM', strcat([p 'EM_'], DG)};
        for k = 1:3
          [g.([fl{k,1} '_tuned']), chr] = assemble(t5, fl{k,2}, fold, yv, tst, val, K);
          SEL(end+1,:) = {coh, seed, sprintf('tmlp_r%d', r), fl{k,1}, chr}; %#ok<SAGROW>
        end
        models.(sprintf('tmlp_r%d', r)) = g;
      end
    end
    if EXCL  % drop records that have an exact feature duplicate inside this cohort (both members of each pair)
      uidc = readlines(fullfile(w3, 'uid.txt')); uidc = uidc(strlength(uidc) > 0);
      [inc, lcf] = ismember(uidc, ftab.record_id); assert(all(inc), 'uid not in Chapman CSV');
      [~, ~, ix] = unique(FX(lcf, :), 'rows'); cnt = accumarray(ix, 1); keep = cnt(ix) == 1;
      y = y(keep); grp = grp(keep); NEXCL(end+1,:) = {coh, seed, nnz(~keep)}; %#ok<SAGROW>
      for lg = fieldnames(models)', for mn2 = fieldnames(models.(lg{1}))'
        models.(lg{1}).(mn2{1}) = models.(lg{1}).(mn2{1})(keep, :); end, end
    end
    % metrics
    lgs = fieldnames(models);
    for i = 1:numel(lgs)
      nm = fieldnames(models.(lgs{i}));
      for j = 1:numel(nm)
        P = models.(lgs{i}).(nm{j});
        assert(all(isfinite(P(:))) && max(abs(sum(P,2) - 1)) < 1e-4, 'bad probabilities');
        M(end+1,:) = {coh, seed, lgs{i}, nm{j}, 100*mf1(y, am(P), K), mauroc(y, P, K), nllp(y, P), brier(y, P, K), ece(y, P)}; %#ok<SAGROW>
      end
    end
    % contrasts + bootstrap (MATLAB RNG; patient-blocked)
    rng(2026 + seed, 'twister');
    [~, ~, gi] = unique(grp); G = max(gi); mem = accumarray(gi, (1:numel(gi))', [], @(v) {v});
    idx = cell(B,1); for b = 1:B, idx{b} = vertcat(mem{randi(G, G, 1)}); end
    for k = 1:size(CON,1)
      if ~isfield(models, CON{k,1}), continue, end
      pa = am(models.(CON{k,1}).(CON{k,2})); pb = am(models.(CON{k,1}).(CON{k,3}));
      dd = 100*(mf1(y, pa, K) - mf1(y, pb, K)); bs = zeros(B,1);
      for b = 1:B, ii = idx{b}; bs(b) = 100*(mf1(y(ii), pa(ii), K) - mf1(y(ii), pb(ii), K)); end
      q = pctlin(bs, [2.5 97.5]);  % numpy default 'linear' percentile
      C(end+1,:) = {coh, seed, CON{k,1}, [CON{k,2} ' - ' CON{k,3}], dd, q(1), q(2)}; %#ok<SAGROW>
    end
    if ~EXCL && isfield(models, 'tmlp_r0')  % E3 r-averaged contrasts, same index vectors applied to all r
      for ab = {{'D_tuned','S_tuned'}, {'D_tuned','EM_tuned'}, {'D_tuned','H'}}
        a = ab{1}{1}; b = ab{1}{2}; pa = cell(3,1); pb = cell(3,1);
        for r = 0:2, g = models.(sprintf('tmlp_r%d', r)); pa{r+1} = am(g.(a)); pb{r+1} = am(g.(b)); end
        dd = 100 * mean(arrayfun(@(r) mf1(y, pa{r}, K) - mf1(y, pb{r}, K), 1:3)); bs = zeros(B,1);
        for bb = 1:B, ii = idx{bb}; bs(bb) = 100 * mean(arrayfun(@(r) mf1(y(ii), pa{r}(ii), K) - mf1(y(ii), pb{r}(ii), K), 1:3)); end
        q = pctlin(bs, [2.5 97.5]); RA(end+1,:) = {coh, seed, [a ' - ' b], dd, q(1), q(2)}; %#ok<SAGROW>
      end
    end
    fprintf('%s seed %d done (%.0f s)\n', coh, seed, toc);
  end
end
Mt = cell2table(M, 'VariableNames', {'cohort','seed','learner','model','macro_F1','macro_AUROC','NLL','Brier','ECE'});
Ct = cell2table(C, 'VariableNames', {'cohort','seed','learner','contrast','d','lo','hi'});
Tt = cell2table(T, 'VariableNames', {'cohort','seed','fold','xgbT','tabT'});
writetable(Mt, fullfile(OUTD,[PFX 'm_models.csv'])); writetable(Ct, fullfile(OUTD,[PFX 'm_contrasts.csv']));
if ~EXCL, writetable(Tt, fullfile(OUTD,'m_teacher.csv')); end

% ------------------------------------------------------------------ comparison with the Python outputs
R = cell(0, 9);  % check, n_matlab, n_python, n_matched, max_abs_diff, median_abs_diff, n_agree, n_compared, note
addr = @(R, varargin) [R; varargin];
pm = readtable(fullfile(SUM,FM), 'TextType','string'); if EXCL, pm = pm(pm.scope == "excl_dup", :); end
pm.model = string(matlab.lang.makeValidName(cellstr(pm.model)));
key = @(t) strcat(string(t.cohort), '|', string(t.seed), '|', string(t.learner), '|', string(t.model));
[ok, loc] = ismember(key(Mt), key(pm));
mets = {'macro_F1','macro_F1'; 'macro_AUROC','macro_AUROC'; 'NLL','NLL'; 'Brier','Brier'; 'ECE','ECE_top_label_15bin'};
for k = 1:size(mets,1)
  dif = abs(Mt.(mets{k,1})(ok) - pm.(mets{k,2})(loc(ok)));
  R = addr(R, ['model ' mets{k,2}], height(Mt), height(pm), nnz(ok), max(dif), median(dif), NaN, NaN, '');
end
pc = readtable(fullfile(SUM,FC), 'TextType','string'); if EXCL, pc = pc(pc.scope == "excl_dup", :); end
keyc = @(t) strcat(string(t.cohort), '|', string(t.seed), '|', string(t.learner), '|', string(t.contrast));
[okc, lc] = ismember(keyc(Ct), keyc(pc));
dif = abs(Ct.d(okc) - pc.d_macro_F1(lc(okc)));
R = addr(R, 'contrast point estimate (pp)', height(Ct), height(pc), nnz(okc), max(dif), median(dif), NaN, NaN, '');
dlo = abs(Ct.lo(okc) - pc.lo(lc(okc))); dhi = abs(Ct.hi(okc) - pc.hi(lc(okc)));
R = addr(R, 'bootstrap lower bound (pp)', height(Ct), height(pc), nnz(okc), max(dlo), median(dlo), NaN, NaN, 'different RNG: Monte Carlo error expected');
R = addr(R, 'bootstrap upper bound (pp)', height(Ct), height(pc), nnz(okc), max(dhi), median(dhi), NaN, NaN, 'different RNG: Monte Carlo error expected');
sgnM = (Ct.lo(okc) > 0) - (Ct.hi(okc) < 0); sgnP = (pc.lo(lc(okc)) > 0) - (pc.hi(lc(okc)) < 0);
Cm = Ct(okc,:); dis = find(sgnM ~= sgnP);
note = strjoin(arrayfun(@(i) sprintf('%s/%d/%s/%s', Cm.cohort{i}, Cm.seed(i), Cm.learner{i}, Cm.contrast{i}), dis, 'UniformOutput', false), '; ');
R = addr(R, 'CI excludes zero (same decision)', height(Ct), height(pc), nnz(okc), NaN, NaN, nnz(sgnM == sgnP), numel(sgnM), note);

ps = readtable(fullfile(SUM,FS), 'TextType','string'); if EXCL, ps = ps(ps.scope == "excl_dup", :); ps.sd = nan(height(ps), 1); end
[g, gc, gl, gk] = findgroups(string(Ct.cohort), string(Ct.learner), string(Ct.contrast));
mn = splitapply(@mean, Ct.d, g); sd = splitapply(@(x) std(x, 0), Ct.d, g);  % N-1, as pandas
npos = splitapply(@(x) nnz(x > 0), Ct.d, g); nab = splitapply(@(x) nnz(x > 0), Ct.lo, g); nbe = splitapply(@(x) nnz(x < 0), Ct.hi, g);
St = table(gc, gl, gk, mn, sd, npos, nab, nbe, 'VariableNames', {'cohort','learner','contrast','mean','sd','n_pos','n_ci_above0','n_ci_below0'});
writetable(St, fullfile(OUTD,[PFX 'm_summary.csv']));
[oks, ls] = ismember(strcat(St.cohort,'|',St.learner,'|',St.contrast), strcat(ps.cohort,'|',ps.learner,'|',ps.contrast));
dif = abs(St.mean(oks) - ps.mean(ls(oks)));
R = addr(R, 'summary mean (pp)', height(St), height(ps), nnz(oks), max(dif), median(dif), NaN, NaN, '');
dif = abs(St.sd(oks) - ps.sd(ls(oks))); dif = dif(~isnan(dif));
if ~EXCL, R = addr(R, 'summary sd (pp)', height(St), height(ps), nnz(oks), max(dif), median(dif), NaN, NaN, 'single-partition cohorts have no sd'); end
for v = {'n_pos','n_ci_above0','n_ci_below0'}
  R = addr(R, ['summary ' v{1}], height(St), height(ps), nnz(oks), NaN, NaN, nnz(St.(v{1})(oks) == ps.(v{1})(ls(oks))), nnz(oks), '');
end

pse = readtable(fullfile(SUM0,'wp5_selected.csv'), 'TextType','string');
SL = cell(0, 6); nm = 0; bad = strings(0);
for i = 1:size(SEL,1)
  for f = 1:5
    r = pse(pse.cohort == SEL{i,1} & pse.seed == SEL{i,2} & pse.learner == SEL{i,3} & pse.family == SEL{i,4} & pse.fold == f, :);
    v = SEL{i,5}{f}; if isnumeric(v), same = height(r) == 1 && abs(str2double(r.chosen) - v) < 1e-12; else, same = height(r) == 1 && r.chosen == string(v); end
    nm = nm + same; if ~same, bad(end+1) = sprintf('%s/%d/%s/%s/f%d', SEL{i,1:4}, f); end %#ok<SAGROW>
    SL(end+1,:) = {SEL{i,1}, SEL{i,2}, SEL{i,3}, SEL{i,4}, f, string(v)}; %#ok<SAGROW>
  end
end
if ~EXCL, writetable(cell2table(SL, 'VariableNames', {'cohort','seed','learner','family','fold','chosen'}), fullfile(OUTD,'m_selected.csv')); end
R = addr(R, 'selected arm / tau (same)', size(SL,1), height(pse), size(SL,1), NaN, NaN, nm, size(SL,1), char(strjoin(bad, '; ')));

if EXCL
  for i = 1:size(NEXCL,1), R = addr(R, sprintf('records excluded: %s seed %d', NEXCL{i,1:2}), NEXCL{i,3}, NaN, NaN, NaN, NaN, NaN, NaN, 'both members of each within-cohort duplicate pair'); end
else
pt = readtable(fullfile(SUM,'wp5_teacher_inner_oof.csv'), 'TextType','string');
[okt, lt] = ismember(strcat(string(Tt.cohort),'|',string(Tt.seed),'|',string(Tt.fold)), strcat(pt.cohort,'|',string(pt.seed),'|',string(pt.fold)));
dif = abs(100*Tt.xgbT(okt) - pt.xgb_teacher_inner_oof_F1(lt(okt)));
R = addr(R, 'teacher inner OOF F1, XGBoost', height(Tt), height(pt), nnz(okt), max(dif), median(dif), NaN, NaN, '');
dif = abs(100*Tt.tabT(okt) - pt.tabpfn_teacher_inner_oof_F1(lt(okt)));
R = addr(R, 'teacher inner OOF F1, TabPFN', height(Tt), height(pt), nnz(okt), max(dif), median(dif), NaN, NaN, '');
RAt = cell2table(RA, 'VariableNames', {'cohort','seed','contrast','d_ravg','lo','hi'}); writetable(RAt, fullfile(OUTD, 'm_ravg.csv'));
pr = readtable(fullfile(V22, 'results', 'wp5_revision', 'summary_ravg', 'ravg_contrasts_per_seed.csv'), 'TextType', 'string');
[okr, lr] = ismember(strcat(string(RAt.cohort),'|',string(RAt.seed),'|',string(RAt.contrast)), strcat(pr.cohort,'|',string(pr.seed),'|',pr.contrast));
dif = abs(RAt.d_ravg(okr) - pr.d_ravg(lr(okr)));
R = addr(R, 'E3 r-averaged contrast point (pp)', height(RAt), height(pr), nnz(okr), max(dif), median(dif), NaN, NaN, '');
dif = abs([RAt.lo(okr) - pr.lo(lr(okr)); RAt.hi(okr) - pr.hi(lr(okr))]);
R = addr(R, 'E3 r-averaged bootstrap bounds (pp)', height(RAt), height(pr), nnz(okr), max(dif), median(dif), NaN, NaN, 'different RNG: Monte Carlo error expected');
sM = (RAt.lo(okr) > 0) - (RAt.hi(okr) < 0); sP = (pr.lo(lr(okr)) > 0) - (pr.hi(lr(okr)) < 0);
R = addr(R, 'E3 r-averaged CI excludes zero (same decision)', height(RAt), height(pr), nnz(okr), NaN, NaN, nnz(sM == sP), numel(sM), '');
end

Rt = cell2table(R, 'VariableNames', {'check','n_matlab','n_python','n_matched','max_abs_diff','median_abs_diff','n_agree','n_compared','note'});
writetable(Rt, fullfile(OUTD, [PFX 'wp5_matlab_crosscheck.csv']));
disp(Rt(:, 1:8));

info = struct('created', char(datetime('now', 'Format', 'yyyy-MM-dd''T''HH:mm:ss')), 'matlab_version', version, ...
  'script', 'revizyon_v22/wp5/matlab_crosscheck/wp5_xcheck.m', 'script_sha256', sha256file(fullfile(HERE, 'wp5_xcheck.m')), ...
  'prep_script_sha256', sha256file(fullfile(HERE, 'prep_npy.sh')), 'bootstrap_B', B, ...
  'bootstrap_rng', 'MATLAB twister, seed 2026 + partition seed (indices differ from numpy)', ...
  'n_cohorts', numel(cohorts), 'n_partitions', numel(unique(strcat(string(Ct.cohort), '|', string(Ct.seed)))), ...
  'runtime_s', toc, 'excl_dup_mode', EXCL);
for f = {FM, FC, FS}
  info.python_inputs_sha256.(matlab.lang.makeValidName(f{1})) = sha256file(fullfile(SUM, f{1}));
end
info.python_inputs_sha256.wp5_selected_csv = sha256file(fullfile(SUM0, 'wp5_selected.csv'));
if ~EXCL
  info.python_inputs_sha256.wp5_teacher_inner_oof_csv = sha256file(fullfile(SUM0, 'wp5_teacher_inner_oof.csv'));
  info.python_inputs_sha256.ravg_contrasts_per_seed_csv = sha256file(fullfile(V22, 'results', 'wp5_revision', 'summary_ravg', 'ravg_contrasts_per_seed.csv'));
end
fid = fopen(fullfile(OUTD, [PFX 'run_info.json']), 'w'); fprintf(fid, '%s\n', jsonencode(info, 'PrettyPrint', true)); fclose(fid);
fprintf('written to %s\n', OUTD);

% ================================================================== local functions
function [P, chosen] = assemble(dd, cands, fold, yv, tst, val, K)
  P = nan(numel(fold), K); chosen = cell(1,5); cands = cellstr(cands);
  for f = 1:5
    sc = zeros(numel(cands), 2);
    for a = 1:numel(cands)
      q = val(dd, f, cands{a}); sc(a,:) = [mf1(yv{f}, am(q), K) * 100, nllp(yv{f}, q)];
    end
    sc = round(sc, 12); [~, o] = sortrows([-sc(:,1), sc(:,2), (1:numel(cands))']); best = cands{o(1)};
    chosen{f} = best; Q = tst(dd, best); P(fold == f, :) = Q(fold == f, :);
  end
end
function [P, taus] = withprior(fold, vfun, Ptest, yv, prior, TAUS, K)
  P = nan(size(Ptest)); taus = zeros(1,5);
  for f = 1:5
    q = vfun(f); sc = zeros(numel(TAUS), 2);
    for t = 1:numel(TAUS), qa = padj(q, prior{f}, TAUS(t)); sc(t,:) = [mf1(yv{f}, am(qa), K), nllp(yv{f}, qa)]; end
    sc = round(sc, 12); [~, o] = sortrows([-sc(:,1), sc(:,2), (1:numel(TAUS))']); taus(f) = TAUS(o(1));
    P(fold == f, :) = padj(Ptest(fold == f, :), prior{f}, taus(f));
  end
end
function q = padj(p, prior, tau)
  z = log(max(p, 1e-12)) - tau * log(prior); z = exp(z - max(z, [], 2)); q = z ./ sum(z, 2);
end
function q = pctlin(x, p)  % numpy.percentile method='linear'
  x = sort(x(:)); n = numel(x); h = (n - 1) * p / 100 + 1; lo = floor(h); hi = min(lo + 1, n);
  q = x(lo)' + (h - lo) .* (x(hi)' - x(lo)');
end
function c = am(P), [~, c] = max(P, [], 2); end  % first maximum, as numpy argmax
function f = mf1(y, c, K)
  cm = accumarray([y(:) c(:)], 1, [K K]); tp = diag(cm); fp = sum(cm,1)' - tp; fn = sum(cm,2) - tp;
  den = 2*tp + fp + fn; v = zeros(K,1); v(den > 0) = 2*tp(den > 0) ./ den(den > 0); f = mean(v);
end
function v = nllp(y, P), v = -mean(log(min(max(P(sub2ind(size(P), (1:numel(y))', y(:))), 1e-12), 1))); end
function v = brier(y, P, K), v = mean(sum((P - (y(:) == 1:K)).^2, 2)); end
function v = ece(y, P)
  [conf, c] = max(P, [], 2); cor = double(c == y(:)); b = min(floor(conf * 15), 14) + 1;
  n = accumarray(b, 1, [15 1]); a = accumarray(b, cor, [15 1]); s = accumarray(b, conf, [15 1]);
  v = 100 * sum(abs(a(n > 0) - s(n > 0))) / numel(y);
end
function v = mauroc(y, P, K)
  a = zeros(K,1);
  for k = 1:K
    pos = y(:) == k; r = rankavg(P(:,k)); np = nnz(pos); nn = numel(y) - np;
    a(k) = (sum(r(pos)) - np*(np+1)/2) / (np*nn);
  end
  v = 100 * mean(a);
end
function r = rankavg(x)  % average ranks for ties, no toolbox
  [xs, o] = sort(x); n = numel(x); r = zeros(n,1); i = 1;
  while i <= n, j = i; while j < n && xs(j+1) == xs(i), j = j + 1; end, r(o(i:j)) = (i + j) / 2; i = j + 1; end
end
function A = npy(fn)  % minimal .npy reader: little-endian f4/f8/i8/i1 and <U strings, C order
  fid = fopen(fn, 'r'); cl = onCleanup(@() fclose(fid));
  magic = fread(fid, 6, 'uint8=>char')'; assert(strcmp(magic(2:6), 'NUMPY'), 'not npy: %s', fn);
  ver = fread(fid, 2, 'uint8'); if ver(1) == 1, hl = fread(fid, 1, 'uint16'); else, hl = fread(fid, 1, 'uint32'); end
  h = fread(fid, hl, 'uint8=>char')';
  descr = regexp(h, '''descr'':\s*''([^'']+)''', 'tokens', 'once'); descr = descr{1};
  assert(contains(h, '''fortran_order'': False'), 'fortran order unsupported');
  sh = regexp(h, '''shape'':\s*\(([^\)]*)\)', 'tokens', 'once'); sh = str2double(strsplit(strtrim(sh{1}), ','));
  sh = sh(~isnan(sh)); if isscalar(sh), sh = [sh 1]; end
  if startsWith(descr, '<U')
    L = str2double(descr(3:end)); raw = fread(fid, [L, prod(sh)], 'uint32=>uint32');
    A = strings(prod(sh), 1); for i = 1:prod(sh), u = raw(:,i); A(i) = char(u(u > 0))'; end, return
  end
  map = containers.Map({'<f4','<f8','<i8','|i1','<i4','|u1'}, {'single','double','int64','int8','int32','uint8'});
  assert(isKey(map, descr), 'dtype %s unsupported (%s)', descr, fn);
  n = prod(sh); A = fread(fid, n, ['*' map(descr)], 0, 'ieee-le'); assert(numel(A) == n, 'short read');
  if sh(2) > 1 || numel(sh) > 2, A = permute(reshape(A, fliplr(sh)), numel(sh):-1:1); else, A = A(:); end
end

function h = sha256file(fn)
  fid = fopen(fn, 'r'); b = fread(fid, inf, '*uint8'); fclose(fid);
  md = java.security.MessageDigest.getInstance('SHA-256'); d = typecast(md.digest(b), 'uint8');
  h = lower(reshape(dec2hex(d, 2)', 1, []));
end
