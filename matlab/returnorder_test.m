function result = returnorder_test(word,K,order,draws,seed)
%RETURNORDER_TEST One-series conditional Monte Carlo tests at two scales.
    if nargin < 4
        draws = 199;
    end
    if nargin < 5
        seed = 7612026;
    end
    validateattributes(draws, {'numeric'}, {'scalar','integer','positive'});
    [~,~,~,stats] = returnorderpat(word,K);
    [~,a] = max(accumarray(word(:),1,[K 1]));
    previous = rng;
    reset = onCleanup(@() rng(previous));
    rng(seed,'twister');
    samples = zeros(draws,2);
    for d = 1:draws
        [candidate, blocks] = returnorder_permute(word,a,order);
        [~,~,~,stat] = returnorderpat(candidate,K);
        samples(d,:) = stat(a,:);
    end
    p = (1+sum(samples >= stats(a,:),1))/(draws+1);
    result = struct('anchor',a,'blocks',blocks,'statistic',stats(a,:), ...
                    'p_components',p,'p',min(1,2*min(p)), ...
                    'null_mean',mean(samples,1),'null_variance',var(samples,1,1));
end
