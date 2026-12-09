% MATLAB cross-check of the WP3 Chapman duplicate sensitivity analysis (wp3/wp3_chapman_dup_sensitivity.py).
% A second-software recomputation, not an independent review. For the two Chapman cohorts it re-implements, without
% calling the Python code: duplicate detection (exact 50-feature match within the cohort, from the feature CSV); the
% WP3 nested selection from the stored validation scores (highest val Macro F1, ties by val NLL, then grid order);
% Macro F1, macro AUROC, NLL and top-label ECE; per-seed contrasts with a patient-blocked bootstrap of the Macro F1
% difference (B = 2000); and the seed-averaged contrasts with B = 10,000 replicates, two-sided tail estimate and
% Holm adjustment over the two primary contrasts. Bootstrap draws use MATLAB's RNG, so intervals and p-values differ
% from numpy's by Monte Carlo error only. Both scopes ("all", "excl_dup") are computed.
% Inputs : .npy copies made by prep_npy.sh (getenv('WP5_NPY_DIR')); results/wp3/<cohort>/seed*_{mlp,xgb}_val.csv;
%          data_v2/chapman_eligible_features_v2.csv; results/wp3/sensitivity_chapman_dup/*.csv (Python, read only).
% Writes : results/wp5_revision/matlab_crosscheck/wp3dup_matlab_crosscheck.csv, wp3dup_run_info.json,
%          wp3dup_m_contrasts_per_seed.csv, wp3dup_m_contrasts_pooled.csv.
HERE = fileparts(mfilename('fullpath')); V22 = fileparts(fileparts(HERE));
S = getenv('WP5_NPY_DIR'); if isempty(S), S = fullfile(tempdir, 'wp5_npy'); end
assert(isfolder(S), 'run prep_npy.sh first');
W3 = fullfile(V22, 'results', 'wp3'); PY = fullfile(W3, 'sensitivity_chapman_dup');
OUTD = fullfile(V22, 'results', 'wp5_revision', 'matlab_crosscheck');
K = 5; tic
EPSs = {'0.05','0.10','0.15','0.20','0.25','0.30'}; DG = {};
for a = {'0.25','0.50','0.75','1.00'}, for t = {'1','2','4'}, DG{end+1} = ['a' a{1} '_T' t{1}]; end, end %#ok<SAGROW>
ARMS = [{'H'}, strcat('S_e', EPSs), strcat('D_', DG), strcat('EM_', DG)];
FAM = struct('S', {strcat('S_e', EPSs)}, 'D', {strcat('D_', DG)}, 'EM', {strcat('EM_', DG)});
CON = {'D_tuned','S_tuned'; 'D_tuned','EM_tuned'; 'D_tuned','H'; 'S_tuned','H'; 'EM_tuned','H'; 'D_fixed','S_fixed'; 'D_fixed','H'};
PRIM = [true; true; false; false; false; false; false];
SUF = {'pr_int','qrs_dur','qt_int','qtc_frid','tpte_int','p_amp','q_amp','r_amp','s_amp','t_amp','j_amp', ...
       'st60_amp','st_slope','rr_mean','rr_sdnn','rr_rmssd','rr_pnn50','rr_ent','pow_05_5hz','pow_5_15hz', ...
       'pow_15_40hz','spec_ent','zcr','rms','kurtosis'};
ft = readtable(fullfile(V22, 'data_v2', 'chapman_eligible_features_v2.csv'), 'TextType', 'string');
FX = ft{:, [strcat('L1_', SUF), strcat('L2_', SUF)]};
cohorts = {'chapman_quota5000', 'chapman_natural'};
CS = {}; CP = {}; NEX = {};
for ci = 1:2
  coh = cohorts{ci}; d = dir(fullfile(S, coh, 'wp3_seed*_mlp')); seeds = sort(cellfun(@(x) sscanf(x, 'wp3_seed%d_mlp'), {d.name}));
  Ms = cell(numel(seeds), 1);
  for si = 1:numel(seeds)
    seed = seeds(si); dm = fullfile(S, coh, sprintf('wp3_seed%d_mlp', seed)); dx = fullfile(S, coh, sprintf('wp3_seed%d_xgb', seed));
    y = double(npy(fullfile(dm, 'y.npy'))) + 1; fold = double(npy(fullfile(dm, 'fold.npy')));
    uid = rl(fullfile(dm, 'uid.txt')); grp = rl(fullfile(dm, 'group.txt'));
    assert(isequal(rl(fullfile(dx, 'uid.txt')), uid), 'mlp/xgb uid mismatch');
    if si == 1
      [inc, lc] = ismember(uid, ft.record_id); assert(all(inc));
      [~, ~, ix] = unique(FX(lc, :), 'rows'); cnt = accumarray(ix, 1); keep = cnt(ix) == 1; uid0 = uid; y0 = y; g0 = grp;
      NEX(end+1, :) = {coh, nnz(~keep)}; %#ok<SAGROW>
    else
      assert(isequal(uid, uid0) && isequal(y, y0), 'record order differs between seeds');
    end
    val = [readtable(fullfile(W3, coh, sprintf('seed%d_mlp_val.csv', seed)), 'TextType', 'string');
           readtable(fullfile(W3, coh, sprintf('seed%d_xgb_val.csv', seed)), 'TextType', 'string')];
    m = struct('teacher_tabpfn', struct('teacher', double(npy(fullfile(dm, 'teacher_tabpfn.npy')))));
    for lrn = {'mlp', 'xgb'}
      L = lrn{1}; if strcmp(L, 'mlp'), dd = dm; else, dd = dx; end
      ld = @(a) double(npy(fullfile(dd, [L '_' a '.npy'])));
      g = struct('H', ld('H'), 'S_fixed', ld('S_e0.15'), 'D_fixed', ld('D_a0.50_T1'));
      for fam = {'S', 'D', 'EM'}
        P = nan(numel(y), K);
        for f = 1:5
          v = val(val.learner == L & val.fold == f & ismember(val.arm, FAM.(fam{1})), :);
          [~, o] = ismember(v.arm, ARMS);
          [~, best] = sortrows([-v.val_macro_f1, v.val_nll, o]); Q = ld(char(v.arm(best(1))));
          P(fold == f, :) = Q(fold == f, :);
        end
        g.([fam{1} '_tuned']) = P;
      end
      m.(L) = g;
    end
    Ms{si} = m;
  end
  for sc = {'all', 'excl_dup'}
    if strcmp(sc{1}, 'all'), kp = true(numel(y0), 1); else, kp = keep; end
    yk = y0(kp); gk = g0(kp);
    for si = 1:numel(seeds)   % per seed
      rng(2026 + seeds(si), 'twister'); idx = bidx(gk, 2000);
      for lrn = {'mlp', 'xgb'}
        g = Ms{si}.(lrn{1});
        for k = 1:size(CON, 1)
          A = g.(CON{k,1})(kp, :); Bm = g.(CON{k,2})(kp, :); pa = am(A); pb = am(Bm);
          bs = cellfun(@(ii) 100*(mf1(yk(ii), pa(ii), K) - mf1(yk(ii), pb(ii), K)), idx); q = pctlin(bs, [2.5 97.5]);
          CS(end+1, :) = {coh, seeds(si), sc{1}, lrn{1}, [CON{k,1} ' - ' CON{k,2}], 100*(mf1(yk, pa, K) - mf1(yk, pb, K)), ...
            mauroc(yk, A, K) - mauroc(yk, Bm, K), nllp(yk, A) - nllp(yk, Bm), ece(yk, A) - ece(yk, Bm), q(1), q(2)}; %#ok<SAGROW>
        end
      end
    end
    rng(2026, 'twister'); idx = bidx(gk, 10000);   % seed-averaged
    for lrn = {'mlp', 'xgb'}
      names = unique(CON(:)); pre = struct();
      for j = 1:numel(names)
        pre.(names{j}) = cellfun(@(mm) am(mm.(lrn{1}).(names{j})(kp, :)), Ms, 'UniformOutput', false);
      end
      F = @(name, ii) mean(cellfun(@(pr) 100*mf1(yk(ii), pr(ii), K), pre.(name)));
      full = (1:numel(yk))'; dr = struct();
      for j = 1:numel(names), dr.(names{j}) = cellfun(@(ii) F(names{j}, ii), idx); end
      ph = nan(size(CON,1), 1); rows = cell(size(CON,1), 1);
      for k = 1:size(CON, 1)
        dpt = F(CON{k,1}, full) - F(CON{k,2}, full); dw = dr.(CON{k,1}) - dr.(CON{k,2});
        nopp = min(nnz(dw <= 0), nnz(dw >= 0)); ph(k) = min(1, 2*(nopp + 1)/(10000 + 1)); q = pctlin(dw, [2.5 97.5]);
        nl = mean(cellfun(@(mm) nllp(yk, mm.(lrn{1}).(CON{k,1})(kp,:)) - nllp(yk, mm.(lrn{1}).(CON{k,2})(kp,:)), Ms));
        ec = mean(cellfun(@(mm) ece(yk, mm.(lrn{1}).(CON{k,1})(kp,:)) - ece(yk, mm.(lrn{1}).(CON{k,2})(kp,:)), Ms));
        rows{k} = {coh, sc{1}, lrn{1}, [CON{k,1} ' - ' CON{k,2}], dpt, q(1), q(2), ph(k), nl, ec};
      end
      pp = ph(PRIM); [~, o] = sort(pp); adj = zeros(size(pp)); run = 0;
      for i = 1:numel(o), run = max(run, min(1, (numel(o) - i + 1) * pp(o(i)))); adj(o(i)) = run; end
      hol = nan(size(CON,1), 1); hol(PRIM) = adj;
      for k = 1:size(CON,1), CP(end+1, :) = [rows{k}, {hol(k)}]; end %#ok<AGROW>
    end
    fprintf('%s %s done (n = %d, %.0f s)\n', coh, sc{1}, numel(yk), toc);
  end
end
Ct = cell2table(CS, 'VariableNames', {'cohort','seed','scope','learner','contrast','d_macro_F1','d_macro_AUROC','d_NLL','d_ECE_top_label_15bin','d_macro_F1_lo','d_macro_F1_hi'});
Pt = cell2table(CP, 'VariableNames', {'cohort','scope','learner','contrast','d_macro_F1','d_macro_F1_lo','d_macro_F1_hi','p_macro_F1','d_NLL','d_ECE_top_label_15bin','p_macro_F1_holm_primary'});
writetable(Ct, fullfile(OUTD, 'wp3dup_m_contrasts_per_seed.csv')); writetable(Pt, fullfile(OUTD, 'wp3dup_m_contrasts_pooled.csv'));

% ------------------------------------------------------------------ comparison with the Python outputs
R = cell(0, 8); addr = @(R, varargin) [R; varargin];
for i = 1:size(NEX,1)
  ri = jsondecode(fileread(fullfile(PY, 'run_info.json')));
  R = addr(R, ['records excluded: ' NEX{i,1}], NEX{i,2}, ri.records_excluded.(NEX{i,1}), NaN, NaN, NEX{i,2} == ri.records_excluded.(NEX{i,1}), 1, '');
end
pc = readtable(fullfile(PY, 'contrasts_per_seed.csv'), 'TextType', 'string');
kc = @(t) strcat(string(t.cohort), '|', string(t.seed), '|', string(t.scope), '|', string(t.learner), '|', string(t.contrast));
[ok, lo] = ismember(kc(Ct), kc(pc));
for v = {'d_macro_F1','d_macro_AUROC','d_NLL','d_ECE_top_label_15bin'}
  df = abs(Ct.(v{1})(ok) - pc.(v{1})(lo(ok)));
  R = addr(R, ['per-seed ' v{1}], nnz(ok), height(pc), max(df), median(df), NaN, NaN, '');
end
for v = {'d_macro_F1_lo','d_macro_F1_hi'}
  df = abs(Ct.(v{1})(ok) - pc.(v{1})(lo(ok)));
  R = addr(R, ['per-seed ' v{1}], nnz(ok), height(pc), max(df), median(df), NaN, NaN, 'different RNG');
end
sM = (Ct.d_macro_F1_lo(ok) > 0) - (Ct.d_macro_F1_hi(ok) < 0); sP = (pc.d_macro_F1_lo(lo(ok)) > 0) - (pc.d_macro_F1_hi(lo(ok)) < 0);
R = addr(R, 'per-seed CI excludes zero (same decision)', nnz(ok), height(pc), NaN, NaN, nnz(sM == sP), numel(sM), '');
pp = readtable(fullfile(PY, 'contrasts_pooled.csv'), 'TextType', 'string');
kp2 = @(t) strcat(string(t.cohort), '|', string(t.scope), '|', string(t.learner), '|', string(t.contrast));
[ok, lo] = ismember(kp2(Pt), kp2(pp));
for v = {'d_macro_F1','d_NLL','d_ECE_top_label_15bin'}
  df = abs(Pt.(v{1})(ok) - pp.(v{1})(lo(ok)));
  R = addr(R, ['pooled ' v{1}], nnz(ok), height(pp), max(df), median(df), NaN, NaN, '');
end
for v = {'d_macro_F1_lo','d_macro_F1_hi','p_macro_F1'}
  df = abs(Pt.(v{1})(ok) - pp.(v{1})(lo(ok)));
  R = addr(R, ['pooled ' v{1}], nnz(ok), height(pp), max(df), median(df), NaN, NaN, 'different RNG');
end
sM = (Pt.d_macro_F1_lo(ok) > 0) - (Pt.d_macro_F1_hi(ok) < 0); sP = (pp.d_macro_F1_lo(lo(ok)) > 0) - (pp.d_macro_F1_hi(lo(ok)) < 0);
R = addr(R, 'pooled CI excludes zero (same decision)', nnz(ok), height(pp), NaN, NaN, nnz(sM == sP), numel(sM), '');
pr = ~isnan(Pt.p_macro_F1_holm_primary(ok)); hm = Pt.p_macro_F1_holm_primary(ok); hp = pp.p_macro_F1_holm_primary(lo(ok));
R = addr(R, 'pooled Holm p < 0.05 (same decision)', nnz(pr), nnz(~isnan(hp)), NaN, NaN, nnz((hm(pr) < 0.05) == (hp(pr) < 0.05)), nnz(pr), '');
Rt = cell2table(R, 'VariableNames', {'check','n_matlab','n_python','max_abs_diff','median_abs_diff','n_agree','n_compared','note'});
writetable(Rt, fullfile(OUTD, 'wp3dup_matlab_crosscheck.csv')); disp(Rt(:, 1:7));
info = struct('created', char(datetime('now', 'Format', 'yyyy-MM-dd''T''HH:mm:ss')), 'matlab_version', version, ...
  'script_sha256', sha256file(fullfile(HERE, 'wp3_dup_xcheck.m')), 'prep_script_sha256', sha256file(fullfile(HERE, 'prep_npy.sh')), ...
  'python_contrasts_per_seed_sha256', sha256file(fullfile(PY, 'contrasts_per_seed.csv')), ...
  'python_contrasts_pooled_sha256', sha256file(fullfile(PY, 'contrasts_pooled.csv')), 'runtime_s', toc);
fid = fopen(fullfile(OUTD, 'wp3dup_run_info.json'), 'w'); fprintf(fid, '%s\n', jsonencode(info, 'PrettyPrint', true)); fclose(fid);

% ================================================================== local functions
function idx = bidx(g, B)
  [~, ~, gi] = unique(g); G = max(gi); mem = accumarray(gi, (1:numel(gi))', [], @(v) {v});
  idx = cell(B, 1); for b = 1:B, idx{b} = vertcat(mem{randi(G, G, 1)}); end
end
function s = rl(fn), s = readlines(fn); s = s(strlength(s) > 0); end
function q = pctlin(x, p)
  x = sort(x(:)); n = numel(x); h = (n - 1) * p / 100 + 1; lo = floor(h); hi = min(lo + 1, n);
  q = x(lo)' + (h - lo) .* (x(hi)' - x(lo)');
end
function c = am(P), [~, c] = max(P, [], 2); end
function f = mf1(y, c, K)
  cm = accumarray([y(:) c(:)], 1, [K K]); tp = diag(cm); fp = sum(cm,1)' - tp; fn = sum(cm,2) - tp;
  den = 2*tp + fp + fn; v = zeros(K,1); v(den > 0) = 2*tp(den > 0) ./ den(den > 0); f = mean(v);
end
function v = nllp(y, P), v = -mean(log(min(max(P(sub2ind(size(P), (1:numel(y))', y(:))), 1e-12), 1))); end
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
function r = rankavg(x)
  [xs, o] = sort(x); n = numel(x); r = zeros(n,1); i = 1;
  while i <= n, j = i; while j < n && xs(j+1) == xs(i), j = j + 1; end, r(o(i:j)) = (i + j) / 2; i = j + 1; end
end
function h = sha256file(fn)
  fid = fopen(fn, 'r'); b = fread(fid, inf, '*uint8'); fclose(fid);
  md = java.security.MessageDigest.getInstance('SHA-256'); d = typecast(md.digest(b), 'uint8');
  h = lower(reshape(dec2hex(d, 2)', 1, []));
end
function A = npy(fn)
  fid = fopen(fn, 'r'); cl = onCleanup(@() fclose(fid));
  magic = fread(fid, 6, 'uint8=>char')'; assert(strcmp(magic(2:6), 'NUMPY'), 'not npy: %s', fn);
  ver = fread(fid, 2, 'uint8'); if ver(1) == 1, hl = fread(fid, 1, 'uint16'); else, hl = fread(fid, 1, 'uint32'); end
  h = fread(fid, hl, 'uint8=>char')';
  descr = regexp(h, '''descr'':\s*''([^'']+)''', 'tokens', 'once'); descr = descr{1};
  sh = regexp(h, '''shape'':\s*\(([^\)]*)\)', 'tokens', 'once'); sh = str2double(strsplit(strtrim(sh{1}), ','));
  sh = sh(~isnan(sh)); if isscalar(sh), sh = [sh 1]; end
  map = containers.Map({'<f4','<f8','<i8','|i1','<i4','|u1'}, {'single','double','int64','int8','int32','uint8'});
  assert(isKey(map, descr), 'dtype %s unsupported (%s)', descr, fn);
  n = prod(sh); A = fread(fid, n, ['*' map(descr)], 0, 'ieee-le');
  if sh(2) > 1 || numel(sh) > 2, A = permute(reshape(A, fliplr(sh)), numel(sh):-1:1); else, A = A(:); end
end
