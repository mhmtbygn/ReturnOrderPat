function extract(ds, method, L)
% Runs one archived extractor unchanged on the exported windows; resumable in chunks of 100 windows.
pkg load signal; addpath('compat'); addpath('code');
S = load(sprintf('../../.cache_r4/win_%s_%ds.mat', ds, L)); X = S.X; n = size(X,1);
outdir = sprintf('feat_%s_%s_%ds', ds, method, L); if ~exist(outdir,'dir'), mkdir(outdir); end
for c0 = 1:100:n
    f = sprintf('%s/chunk_%05d.mat', outdir, c0);
    if exist(f,'file'), continue; end
    c1 = min(n, c0+99); F = [];
    for i = c0:c1
        x = squeeze(X(i,:,:));
        switch method
            case 'biomarkerpat', v = biomarkerpat(x);
            case 'BioTWavePat',  v = BioTWavePat(x);
            case 'CodonPat',     v = CodonPat(x, 128);
        end
        F(i-c0+1,:) = double(v(:)');
    end
    save('-v7', f, 'F'); printf('%s %s %d/%d\n', ds, method, c1, n); fflush(stdout);
end
end
