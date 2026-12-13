function test_returnorderpat()
%TEST_RETURNORDERPAT Run the analytical certificate and invariance checks.
    u = 'ABABACABACACA'-'A'+1;
    v = 'ABACACABABACA'-'A'+1;
    [R,H,L] = returnorderpat(u,3);
    S = returnorderpat(v,3);
    assert(abs(R(1,2,3)-7/9)<1e-14);
    assert(abs(S(1,2,3)-1/9)<1e-14);
    [B,BH,BL] = returnorderpat(fliplr(u),3);
    assert(isequal(B,-R) && isequal(BH,H) && isequal(BL,-L));
    for k = 1:3
        assert(isequal(motifs(u,k,3),motifs(v,k,3)));
    end
    x = repmat([1 1 2 1 1 3 1 1 4],1,18);
    for order = 1:2
        for t = 1:20
            y = returnorder_permute(x,1,order);
            assert(isequal(x(1:order),y(1:order)));
            assert(isequal(x(end-order+1:end),y(end-order+1:end)));
            assert(isequal(motifs(x,order+1,4),motifs(y,order+1,4)));
        end
        test = returnorder_test(x,4,order,199,42);
        assert(test.p <= .05);
    end
    rng(12);
    signal = randn(640,14);
    word = returnorder_eeg(signal);
    back = returnorder_eeg(flipud(signal));
    assert(isequal(word,fliplr(back)));
    disp('MATLAB ReturnOrderPat checks passed.')
end

function h = motifs(x,q,K)
    n = numel(x)-q+1;
    ids = zeros(n,1);
    for i = 1:q
        ids = K*ids + x(i:i+n-1).'-1;
    end
    h = accumarray(ids+1,1,[K^q 1]);
end
