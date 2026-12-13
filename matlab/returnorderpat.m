function [R, H, L, T] = returnorderpat(word, K)
%RETURNORDERPAT Return-order tensors for a vector of labels 1,...,K.
% R(a,i,j) is the mean signed departure/arrival precedence.
% H(a,i,j) counts supported pairs across both marks.
% L(a,i,j) is the signed adjacent-return score.
% T(a,:) contains the all-pairs and adjacent permutation statistics.
    if nargin < 2
        K = max(word);
    end
    validateattributes(word, {'numeric'}, ...
        {'vector','nonempty','integer','positive','<=',K});
    validateattributes(K, {'numeric'}, {'scalar','integer','positive'});
    word = reshape(word,1,[]);
    R = zeros(K,K,K);
    H = zeros(K,K,K);
    L = zeros(K,K,K);
    T = zeros(K,2);
    for a = 1:K
        cuts = find(word == a);
        first = cuts(1:end-1);
        last = cuts(2:end);
        keep = last-first > 1;
        departure = word(first(keep)+1);
        arrival = word(last(keep)-1);
        m = numel(departure);
        [d1,h1,l1] = count_marks(departure,K);
        [d2,h2,l2] = count_marks(arrival,K);
        support = h1+h2;
        allPairs = (d1./max(h1,1) + d2./max(h2,1))/2;
        nearPairs = (l1+l2)/(2*max(m-1,1));
        R(a,:,:) = reshape(allPairs,1,K,K);
        H(a,:,:) = reshape(support,1,K,K);
        L(a,:,:) = reshape(nearPairs,1,K,K);
        T(a,1) = sum(sum(triu((d1+d2).^2./(2*max(support,1)),1)));
        T(a,2) = sum(sum(triu((l1+l2).^2,1)))/(2*max(m-1,1));
    end
end

function [D,H,L] = count_marks(marks,K)
    n = zeros(K,1);
    pairs = zeros(K);
    adjacent = zeros(K);
    for t = 1:numel(marks)
        j = marks(t);
        pairs(:,j) = pairs(:,j) + n;
        n(j) = n(j) + 1;
        if t > 1
            i = marks(t-1);
            adjacent(i,j) = adjacent(i,j) + 1;
        end
    end
    D = pairs-pairs.';
    H = n*n.';
    H(1:K+1:end) = 0;
    L = adjacent-adjacent.';
end
