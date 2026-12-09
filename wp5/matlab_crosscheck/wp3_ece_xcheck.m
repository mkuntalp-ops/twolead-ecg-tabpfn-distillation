% MATLAB cross-check of the WP3 top-label ECE values and intervals (results/wp3/summary/wp3_metrics_per_seed.csv and
% wp3_contrasts_per_seed.csv, summarised by wp3/wp3_ece_summary.py for Reviewer 1, item 22).
% A second-software recomputation, not an independent review. For all five cohorts it re-implements, without calling
% the Python code, the WP3 nested selection from the stored validation scores (highest val Macro F1, ties by val NLL,
% then grid order), the 15-bin top-label ECE, and per-partition patient-blocked percentile bootstrap intervals
% (B = 2000) of each model's ECE and of the ECE difference of the seven WP3 contrasts. Bootstrap draws use MATLAB's
% RNG, so intervals differ from numpy's by Monte Carlo error only; point estimates should agree to rounding error.
% Inputs : .npy copies made by prep_npy.sh (getenv('WP5_NPY_DIR')); results/wp3/<cohort>/seed*_{mlp,xgb}_val.csv;
%          results/wp3/summary/wp3_metrics_per_seed.csv, wp3_contrasts_per_seed.csv (Python, read only).
% Writes : results/wp5_revision/matlab_crosscheck/wp3ece_matlab_crosscheck.csv, wp3ece_run_info.json,
%          wp3ece_m_models.csv, wp3ece_m_contrasts.csv.
HERE = fileparts(mfilename('fullpath')); V22 = fileparts(fileparts(HERE));
S = getenv('WP5_NPY_DIR'); if isempty(S), S = fullfile(tempdir, 'wp5_npy'); end
assert(isfolder(S), 'run prep_npy.sh first');
W3 = fullfile(V22, 'results', 'wp3'); SUMD = fullfile(W3, 'summary');
OUTD = fullfile(V22, 'results', 'wp5_revision', 'matlab_crosscheck');
K = 5; B = 2000; tic
EPSs = {'0.05','0.10','0.15','0.20','0.25','0.30'}; DG = {};
for a = {'0.25','0.50','0.75','1.00'}, for t = {'1','2','4'}, DG{end+1} = ['a' a{1} '_T' t{1}]; end, end %#ok<SAGROW>
ARMS = [{'H'}, strcat('S_e', EPSs), strcat('D_', DG), strcat('EM_', DG)];
FAM = struct('S', {strcat('S_e', EPSs)}, 'D', {strcat('D_', DG)}, 'EM', {strcat('EM_', DG)});
CON = {'D_tuned','S_tuned'; 'D_tuned','EM_tuned'; 'D_tuned','H'; 'S_tuned','H'; 'EM_tuned','H'; 'D_fixed','S_fixed'; 'D_fixed','H'};
MODELS = {'H','S_fixed','D_fixed','S_tuned','D_tuned','EM_tuned'};
cohorts = {'ptbxl_quota5000','ptbxl_natural5000','ptbxl_natural15160','chapman_quota5000','chapman_natural'};
MM = {}; CC = {};
for ci = 1:numel(cohorts)
  coh = cohorts{ci}; d = dir(fullfile(S, coh, 'wp3_seed*_mlp')); seeds = sort(cellfun(@(x) sscanf(x, 'wp3_seed%d_mlp'), {d.name}));
  for si = 1:numel(seeds)
    seed = seeds(si); dm = fullfile(S, coh, sprintf('wp3_seed%d_mlp', seed)); dx = fullfile(S, coh, sprintf('wp3_seed%d_xgb', seed));
    y = double(npy(fullfile(dm, 'y.npy'))) + 1; fold = double(npy(fullfile(dm, 'fold.npy'))); grp = rl(fullfile(dm, 'group.txt'));
    assert(isequal(rl(fullfile(dx, 'uid.txt')), rl(fullfile(dm, 'uid.txt'))), 'mlp/xgb uid mismatch');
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
    rng(2026 + seed, 'twister'); idx = bidx(grp, B);
    for lrn = {'teacher_tabpfn', 'mlp', 'xgb'}
      g = m.(lrn{1}); nm = fieldnames(g); bsm = struct();
      for j = 1:numel(nm)
        P = g.(nm{j}); bsm.(nm{j}) = cellfun(@(ii) ece(y(ii), P(ii, :)), idx); q = pctlin(bsm.(nm{j}), [2.5 97.5]);
        MM(end+1, :) = {coh, seed, lrn{1}, nm{j}, ece(y, P), q(1), q(2)}; %#ok<SAGROW>
      end
      if strcmp(lrn{1}, 'teacher_tabpfn'), continue, end
      for k = 1:size(CON, 1)
        q = pctlin(bsm.(CON{k,1}) - bsm.(CON{k,2}), [2.5 97.5]);
        CC(end+1, :) = {coh, seed, lrn{1}, [CON{k,1} ' - ' CON{k,2}], ece(y, g.(CON{k,1})) - ece(y, g.(CON{k,2})), q(1), q(2)}; %#ok<SAGROW>
      end
    end
    fprintf('%s seed %d done (%.0f s)\n', coh, seed, toc);
  end
end
Mt = cell2table(MM, 'VariableNames', {'cohort','seed','learner','model','ECE','lo','hi'});
Ct = cell2table(CC, 'VariableNames', {'cohort','seed','learner','contrast','d_ECE','lo','hi'});
writetable(Mt, fullfile(OUTD, 'wp3ece_m_models.csv')); writetable(Ct, fullfile(OUTD, 'wp3ece_m_contrasts.csv'));

% ------------------------------------------------------------------ comparison with the Python outputs
E = 'ECE_top_label_15bin'; R = cell(0, 8); addr = @(R, varargin) [R; varargin];
pm = readtable(fullfile(SUMD, 'wp3_metrics_per_seed.csv'), 'TextType', 'string');
key = @(t, c) strcat(string(t.cohort), '|', string(t.seed), '|', string(t.learner), '|', string(t.(c)));
[ok, lo] = ismember(key(Mt, 'model'), key(pm, 'model'));
df = abs(Mt.ECE(ok) - pm.(E)(lo(ok))); R = addr(R, 'model ECE point', height(Mt), height(pm), nnz(ok), max(df), median(df), '');
df = abs([Mt.lo(ok) - pm.([E '_lo'])(lo(ok)); Mt.hi(ok) - pm.([E '_hi'])(lo(ok))]);
R = addr(R, 'model ECE bootstrap bounds', height(Mt), height(pm), nnz(ok), max(df), median(df), 'different RNG');
pc = readtable(fullfile(SUMD, 'wp3_contrasts_per_seed.csv'), 'TextType', 'string');
[ok, lo] = ismember(key(Ct, 'contrast'), key(pc, 'contrast'));
df = abs(Ct.d_ECE(ok) - pc.(['d_' E])(lo(ok))); R = addr(R, 'contrast ECE difference point', height(Ct), height(pc), nnz(ok), max(df), median(df), '');
df = abs([Ct.lo(ok) - pc.(['d_' E '_lo'])(lo(ok)); Ct.hi(ok) - pc.(['d_' E '_hi'])(lo(ok))]);
R = addr(R, 'contrast ECE bootstrap bounds', height(Ct), height(pc), nnz(ok), max(df), median(df), 'different RNG');
sM = (Ct.lo(ok) > 0) - (Ct.hi(ok) < 0); sP = (pc.(['d_' E '_lo'])(lo(ok)) > 0) - (pc.(['d_' E '_hi'])(lo(ok)) < 0);
Rt = cell2table(R, 'VariableNames', {'check','n_matlab','n_python','n_matched','max_abs_diff','median_abs_diff','note'});
Rt.n_agree = nan(height(Rt), 1); Rt.n_compared = nan(height(Rt), 1);
Rt = [Rt; {'contrast ECE CI excludes zero (same decision)', height(Ct), height(pc), nnz(ok), NaN, NaN, '', nnz(sM == sP), numel(sM)}];
writetable(Rt, fullfile(OUTD, 'wp3ece_matlab_crosscheck.csv')); disp(Rt(:, [1:6 8 9]));
disp(Ct(sM ~= sP, :)); dis = find(ok); dis = dis(sM ~= sP);
for i = dis', fprintf('python: %s | %g [%g, %g]\n', key(Ct(i,:), 'contrast'), pc.(['d_' E])(lo(i)), pc.(['d_' E '_lo'])(lo(i)), pc.(['d_' E '_hi'])(lo(i))); end
info = struct('created', char(datetime('now', 'Format', 'yyyy-MM-dd''T''HH:mm:ss')), 'matlab_version', version, ...
  'script_sha256', sha256file(fullfile(HERE, 'wp3_ece_xcheck.m')), 'prep_script_sha256', sha256file(fullfile(HERE, 'prep_npy.sh')), ...
  'python_metrics_per_seed_sha256', sha256file(fullfile(SUMD, 'wp3_metrics_per_seed.csv')), ...
  'python_contrasts_per_seed_sha256', sha256file(fullfile(SUMD, 'wp3_contrasts_per_seed.csv')), 'runtime_s', toc);
fid = fopen(fullfile(OUTD, 'wp3ece_run_info.json'), 'w'); fprintf(fid, '%s\n', jsonencode(info, 'PrettyPrint', true)); fclose(fid);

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
