% WP3/WP5 partition and leakage audit in MATLAB (a second-software check of the stored splits, not an
% independent review). Works only from stored indices, labels and identifiers plus the feature CSVs; it does not
% re-run the Python partition generator. Checks, per cohort / partition seed / outer fold:
%   - identifiers and labels are identical across all stored .npz files and agree with the feature CSV
%     (label column, patient_id), and the record set matches the cohort definition;
%   - student-train, student-val and outer-test indices are disjoint and cover the cohort; every record is in the
%     outer test set exactly once; the stored fold vector agrees with the test indices;
%   - no patient (patient_id from the CSV) appears in more than one of student-train / student-val / test;
%   - no exact duplicate 50-feature vector is shared between training (student-train + val) and test;
%   - class proportions of each subset against the cohort (stratification);
%   - stored teacher / validation arrays have the row counts of the subsets they belong to.
% Inputs : .npy/.txt copies made by prep_npy.sh in getenv('WP5_NPY_DIR'); revizyon_v22/data_v2/*.csv (read only).
% Writes : revizyon_v22/results/wp5_revision/matlab_crosscheck/wp5_partition_audit.csv (one row per check and unit),
%          wp5_partition_audit_summary.csv, partition_audit_run_info.json.
HERE = fileparts(mfilename('fullpath'));
V22 = fileparts(fileparts(HERE));
S = getenv('WP5_NPY_DIR'); if isempty(S), S = fullfile(tempdir, 'wp5_npy'); end
assert(isfolder(S), 'run prep_npy.sh first (WP5_NPY_DIR = %s)', S);
D2 = fullfile(V22, 'data_v2');
OUTD = fullfile(V22, 'results', 'wp5_revision', 'matlab_crosscheck');
if ~exist(OUTD, 'dir'), mkdir(OUTD); end
K = 5; tic
SUF = {'pr_int','qrs_dur','qt_int','qtc_frid','tpte_int','p_amp','q_amp','r_amp','s_amp','t_amp','j_amp', ...
       'st60_amp','st_slope','rr_mean','rr_sdnn','rr_rmssd','rr_pnn50','rr_ent','pow_05_5hz','pow_5_15hz', ...
       'pow_15_40hz','spec_ent','zcr','rms','kurtosis'};
FEAT = [strcat('L1_', SUF), strcat('L2_', SUF)];
opts = @(f) setvartype(detectImportOptions(f, 'TextType', 'string'), {'patient_id'}, 'string');
csvq = readtable(fullfile(D2, 'ptbxl_54features_v2.csv'), opts(fullfile(D2, 'ptbxl_54features_v2.csv')));
csve = readtable(fullfile(D2, 'ptbxl_eligible_cohort_15160_features_v2.csv'), opts(fullfile(D2, 'ptbxl_eligible_cohort_15160_features_v2.csv')));
csvc = readtable(fullfile(D2, 'chapman_eligible_features_v2.csv'), opts(fullfile(D2, 'chapman_eligible_features_v2.csv')));
src = struct( ...
  'ptbxl_quota5000',    struct('t', csvq, 'uid', string(csvq.ecg_id), 'y', csvq.target_s1, 'def', true(height(csvq),1), 'subset', false), ...
  'ptbxl_natural5000',  struct('t', csve, 'uid', string(csve.ecg_id), 'y', csve.target_class, 'def', true(height(csve),1), 'subset', true), ...
  'ptbxl_natural15160', struct('t', csve, 'uid', string(csve.ecg_id), 'y', csve.target_class, 'def', true(height(csve),1), 'subset', false), ...
  'chapman_quota5000',  struct('t', csvc, 'uid', string(csvc.record_id), 'y', csvc.target_class, 'def', csvc.in_quota_5000 == 1, 'subset', false), ...
  'chapman_natural',    struct('t', csvc, 'uid', string(csvc.record_id), 'y', csvc.target_class, 'def', true(height(csvc),1), 'subset', false));
cohorts = fieldnames(src)';

R = cell(0, 7);  % cohort, seed, fold, check, value, pass, note
add = @(R, c, s, f, chk, v, p, note) [R; {c, s, f, chk, v, p, note}];
for ci = 1:numel(cohorts)
  coh = cohorts{ci}; s0 = src.(coh); d = dir(fullfile(S, coh, 'wp3_seed*_mlp'));
  seeds = sort(cellfun(@(x) sscanf(x, 'wp3_seed%d_mlp'), {d.name}));
  uidPrev = strings(0);
  for seed = seeds
    w3 = fullfile(S, coh, sprintf('wp3_seed%d_mlp', seed)); tz = fullfile(S, coh, sprintf('wp3_seed%d_teacher', seed));
    uid = rl(fullfile(w3, 'uid.txt')); y = double(npy(fullfile(w3, 'y.npy'))); grp = rl(fullfile(w3, 'group.txt'));
    fold = double(npy(fullfile(w3, 'fold.npy'))); n = numel(uid);
    % identifiers and labels identical across every stored file of this partition
    dd = [dir(fullfile(S, coh, sprintf('wp3_seed%d_*', seed))); dir(fullfile(S, coh, sprintf('wp5_seed%d_*', seed)))];
    same_uid = true; same_y = true; nf = 0;
    for j = 1:numel(dd)
      p = fullfile(dd(j).folder, dd(j).name);
      if isfile(fullfile(p, 'uid.txt')), same_uid = same_uid && isequal(rl(fullfile(p, 'uid.txt')), uid); nf = nf + 1; end
      if isfile(fullfile(p, 'y.npy')), same_y = same_y && isequal(double(npy(fullfile(p, 'y.npy'))), y); end
    end
    R = add(R, coh, seed, 0, 'uid identical across stored files', nf, same_uid, sprintf('%d files', nf));
    R = add(R, coh, seed, 0, 'y identical across stored files', nf, same_y, '');
    R = add(R, coh, seed, 0, 'uid unique', numel(unique(uid)), numel(unique(uid)) == n, '');
    % agreement with the feature CSV and the cohort definition
    [inCsv, loc] = ismember(uid, s0.uid);
    R = add(R, coh, seed, 0, 'all uid found in feature CSV', nnz(inCsv), all(inCsv), '');
    loc = loc(inCsv);
    R = add(R, coh, seed, 0, 'y equals CSV label', nnz(y == s0.y(loc)), all(y == s0.y(loc)), '');
    pid = s0.t.patient_id(loc);
    R = add(R, coh, seed, 0, 'group equals CSV patient_id', nnz(grp == pid), all(grp == pid), '');
    if s0.subset
      pc = 100 * accumarray(y + 1, 1, [K 1]) / n; pe = 100 * accumarray(s0.y + 1, 1, [K 1]) / numel(s0.y);
      R = add(R, coh, seed, 0, 'stratified subset: n and max class-share diff vs parent (pp)', max(abs(pc - pe)), ...
              n == 5000 && max(abs(pc - pe)) < 0.1, sprintf('n=%d of %d', n, numel(s0.uid)));
    else
      want = s0.uid(s0.def);
      R = add(R, coh, seed, 0, 'record set equals cohort definition', numel(want), isequal(sort(uid), sort(want)), '');
      R = add(R, coh, seed, 0, 'record order equals CSV order (1 = yes; informational)', double(isequal(uid, want)), true, 'informational');
    end
    if ~isempty(uidPrev)
      R = add(R, coh, seed, 0, 'same records as previous seed', n, isequal(uid, uidPrev), '');
    end
    uidPrev = uid;
    npat = numel(unique(pid));
    R = add(R, coh, seed, 0, 'records per patient > 1 (count of patients)', nnz(accumarray(findgroups(pid), 1) > 1), true, ...
            sprintf('%d patients, %d records', npat, n));
    X = s0.t{loc, FEAT};
    [~, ~, ix] = unique(X, 'rows'); dup = nnz(accumarray(ix, 1) > 1);
    R = add(R, coh, seed, 0, 'duplicate feature vectors within cohort (groups)', dup, true, 'informational');
    prop0 = accumarray(y + 1, 1, [K 1]) / n;
    tecount = zeros(n, 1);
    for f = 1:5
      str = double(npy(fullfile(tz, sprintf('f%d_s_tr.npy', f)))) + 1;
      sv  = double(npy(fullfile(tz, sprintf('f%d_s_val.npy', f)))) + 1;
      te  = double(npy(fullfile(tz, sprintf('f%d_te.npy', f)))) + 1;
      tecount(te) = tecount(te) + 1;
      R = add(R, coh, seed, f, 'indices in range and unique within subset', numel(str) + numel(sv) + numel(te), ...
              all([str; sv; te] >= 1 & [str; sv; te] <= n) && numel(unique(str)) == numel(str) && numel(unique(sv)) == numel(sv) && numel(unique(te)) == numel(te), '');
      ov = numel(intersect(str, sv)) + numel(intersect(str, te)) + numel(intersect(sv, te));
      R = add(R, coh, seed, f, 'record overlap train/val/test', ov, ov == 0, '');
      R = add(R, coh, seed, f, 'train+val+test cover cohort', numel(union(union(str, sv), te)), numel(union(union(str, sv), te)) == n, '');
      R = add(R, coh, seed, f, 'fold vector equals test indices', nnz(fold == f), isequal(sort(find(fold == f)), sort(te)), '');
      pv = numel(intersect(pid(str), pid(sv))); pt = numel(intersect(pid([str; sv]), pid(te)));
      R = add(R, coh, seed, f, 'patient overlap train-val', pv, pv == 0, '');
      R = add(R, coh, seed, f, 'patient overlap (train+val)-test', pt, pt == 0, '');
      sh = nnz(ismember(X(te, :), X([str; sv], :), 'rows'));
      R = add(R, coh, seed, f, 'test rows with an exact feature duplicate in train+val', sh, sh == 0, '');
      dev = 0;
      for sub = {str, sv, te}, dev = max(dev, 100 * max(abs(accumarray(y(sub{1}) + 1, 1, [K 1]) / numel(sub{1}) - prop0))); end
      R = add(R, coh, seed, f, 'max class-share deviation of train/val/test vs cohort (pp)', dev, dev < 2, 'threshold 2 pp');
      r1 = size(npy(fullfile(tz, sprintf('f%d_teacher_inner_oof.npy', f))), 1);
      ok = r1 == numel(str); nt = 1;
      xt = fullfile(S, coh, sprintf('wp5_seed%d_xgbteacher', seed));
      if isfolder(xt), ok = ok && size(npy(fullfile(xt, sprintf('f%d_xgbteacher_inner_oof.npy', f))), 1) == numel(str); nt = nt + 1; end
      vv = dir(fullfile(S, coh, sprintf('wp5_seed%d_*', seed), sprintf('val_f%d_*.npy', f)));
      for j = 1:numel(vv), ok = ok && size(npy(fullfile(vv(j).folder, vv(j).name)), 1) == numel(sv); end
      R = add(R, coh, seed, f, 'teacher/val array rows match subset sizes', nt + numel(vv), ok, sprintf('%d arrays', nt + numel(vv)));
    end
    R = add(R, coh, seed, 0, 'every record in outer test exactly once', nnz(tecount == 1), all(tecount == 1), '');
    fprintf('%s seed %d done (%.0f s)\n', coh, seed, toc);
  end
end
Rt = cell2table(R, 'VariableNames', {'cohort','seed','fold','check','value','pass','note'});
writetable(Rt, fullfile(OUTD, 'wp5_partition_audit.csv'));
[g, chk] = findgroups(string(Rt.check));
Sm = table(chk, splitapply(@numel, Rt.pass, g), splitapply(@(p) nnz(p), Rt.pass, g), splitapply(@max, Rt.value, g), ...
           'VariableNames', {'check','n_units','n_pass','max_value'});
writetable(Sm, fullfile(OUTD, 'wp5_partition_audit_summary.csv'));
disp(Sm)
info = struct('created', char(datetime('now', 'Format', 'yyyy-MM-dd''T''HH:mm:ss')), 'matlab_version', version, ...
  'script', 'revizyon_v22/wp5/matlab_crosscheck/wp5_partition_audit.m', ...
  'script_sha256', sha256file(fullfile(HERE, 'wp5_partition_audit.m')), 'prep_script_sha256', sha256file(fullfile(HERE, 'prep_npy.sh')), ...
  'n_checks', height(Rt), 'n_failed', nnz(~Rt.pass), 'runtime_s', toc);
for f = {'ptbxl_54features_v2.csv','ptbxl_eligible_cohort_15160_features_v2.csv','chapman_eligible_features_v2.csv'}
  info.feature_csv_sha256.(matlab.lang.makeValidName(f{1})) = sha256file(fullfile(D2, f{1}));
end
fid = fopen(fullfile(OUTD, 'partition_audit_run_info.json'), 'w'); fprintf(fid, '%s\n', jsonencode(info, 'PrettyPrint', true)); fclose(fid);
fprintf('%d checks, %d failed; written to %s\n', height(Rt), nnz(~Rt.pass), OUTD);

% ================================================================== local functions
function s = rl(fn), s = readlines(fn); s = s(strlength(s) > 0); end
function h = sha256file(fn)
  fid = fopen(fn, 'r'); b = fread(fid, inf, '*uint8'); fclose(fid);
  md = java.security.MessageDigest.getInstance('SHA-256'); d = typecast(md.digest(b), 'uint8');
  h = lower(reshape(dec2hex(d, 2)', 1, []));
end
function A = npy(fn)  % minimal .npy reader (same as wp5_xcheck.m)
  fid = fopen(fn, 'r'); cl = onCleanup(@() fclose(fid));
  magic = fread(fid, 6, 'uint8=>char')'; assert(strcmp(magic(2:6), 'NUMPY'), 'not npy: %s', fn);
  ver = fread(fid, 2, 'uint8'); if ver(1) == 1, hl = fread(fid, 1, 'uint16'); else, hl = fread(fid, 1, 'uint32'); end
  h = fread(fid, hl, 'uint8=>char')';
  descr = regexp(h, '''descr'':\s*''([^'']+)''', 'tokens', 'once'); descr = descr{1};
  assert(contains(h, '''fortran_order'': False'), 'fortran order unsupported');
  sh = regexp(h, '''shape'':\s*\(([^\)]*)\)', 'tokens', 'once'); sh = str2double(strsplit(strtrim(sh{1}), ','));
  sh = sh(~isnan(sh)); if isscalar(sh), sh = [sh 1]; end
  map = containers.Map({'<f4','<f8','<i8','|i1','<i4','|u1'}, {'single','double','int64','int8','int32','uint8'});
  assert(isKey(map, descr), 'dtype %s unsupported (%s)', descr, fn);
  n = prod(sh); A = fread(fid, n, ['*' map(descr)], 0, 'ieee-le'); assert(numel(A) == n, 'short read');
  if sh(2) > 1 || numel(sh) > 2, A = permute(reshape(A, fliplr(sh)), numel(sh):-1:1); else, A = A(:); end
end
