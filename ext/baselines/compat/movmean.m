function y = movmean(x, k)
% MATLAB-compatible movmean(x,k) for a scalar window k along the first non-singleton dimension,
% default 'Endpoints','shrink'. Added because Octave 8 rejects k = 1, which MATLAB accepts (returns x).
% Window: odd k centred; even k covers k/2 samples before and k/2-1 after the current sample.
if k == 1, y = x; return; end
transposed = isrow(x); if transposed, x = x(:); end
n = size(x,1); y = zeros(size(x));
if mod(k,2), b = (k-1)/2; f = b; else, b = k/2; f = k/2-1; end
for i = 1:n
    lo = max(1,i-b); hi = min(n,i+f);
    y(i,:) = mean(x(lo:hi,:),1);
end
if transposed, y = y.'; end
end
