function extract_sub(ds, L, stride)
% CodonPat on a fixed subsample of windows (indices 1:stride:n), unchanged source; resumable in chunks of 50.
pkg load signal; addpath('compat'); addpath('code');
S = load(sprintf('../../.cache_r4/win_%s_%ds.mat', ds, L)); X = S.X; idx = 1:stride:size(X,1); n = numel(idx);
outdir = sprintf('feat_%s_CodonPat_%ds_s%d', ds, L, stride); if ~exist(outdir,'dir'), mkdir(outdir); end
for c0 = 1:50:n
    f = sprintf('%s/chunk_%05d.mat', outdir, c0);
    if exist(f,'file'), continue; end
    c1 = min(n, c0+49); F = []; I = idx(c0:c1);
    for t = 1:numel(I)
        v = CodonPat(squeeze(X(I(t),:,:)), 128); F(t,:) = double(v(:)');
    end
    save('-v7', f, 'F', 'I'); printf('%s %d/%d\n', ds, c1, n); fflush(stdout);
end
end
