function [rows, Tmean, Tobs] = returnorder_moments(word, anchor, order, K)
%RETURNORDER_MOMENTS Exact block-permutation moments of the return-order counts.
% Mirrors returnorder_moments.pair_moments / tall_null_mean (Python). Symbols are
% 1..K (one-based). For every pair i<j with i,j ~= anchor, rows(p) holds
%   D_plus, D_minus   observed departure/arrival signed pair counts
%   H_plus, H_minus   supports n_i*n_j of the two mark words
%   E_plus, E_minus, Var_plus, Var_minus, Cov_plus_minus   exact moments under a
%                     uniform order of the permutable blocks (order 1: excursions
%                     between anchor visits; order 2: segments between ends of aa)
%   E_D, Var_D, Z     for D = D_plus + D_minus; Z = NaN when support or variance is 0
%   status            'ok' | 'zero_support' | 'zero_variance'
%   R_star            (D+/H+ + D-/H-)/2 with zero-support terms set to 0
% Tmean is the exact permutation mean of T_all and Tobs its observed value.
% Identity used: with block-aggregated kernels F(k,l) and S(k) = sum_l F(k,l),
%   Cov(D_f, D_g) = ( sum_{k<l} F_f F_g + sum_k S_f S_g ) / 3,  E[D_f] = fixed-order part.
    word = reshape(word,1,[]);
    visits = find(word == anchor);
    starts = []; dep = []; arr = [];
    for u = 1:numel(visits)-1
        l = visits(u); r = visits(u+1);
        if r - l > 1
            starts(end+1) = l+1; %#ok<AGROW>
            dep(end+1) = word(l+1); %#ok<AGROW>
            arr(end+1) = word(r-1); %#ok<AGROW>
        end
    end
    m = numel(starts);
    if order == 1
        cuts = visits;
    else
        cuts = find(word(1:end-1) == anchor & word(2:end) == anchor) + 1;
    end
    nb = max(numel(cuts)-1, 0);
    block = zeros(1, m);                       % 0 = fixed prefix/suffix piece
    if nb >= 1
        for u = 1:m
            s = starts(u);
            if s <= cuts(1) || s > cuts(end)
                continue
            end
            block(u) = find(cuts < s, 1, 'last');
        end
    end
    upper = triu(true(m), 1);
    if nb >= 2 && m > 0
        movable = (block' > 0) & (block > 0) & (block' ~= block);
        B = zeros(m, nb);
        sel = find(block > 0);
        B(sub2ind([m nb], sel, block(sel))) = 1;
    else
        movable = false(m);
        B = zeros(m, 0);
    end
    rows = struct('anchor',{},'i',{},'j',{},'D_plus',{},'D_minus',{},'H_plus',{},'H_minus',{}, ...
                  'E_plus',{},'E_minus',{},'Var_plus',{},'Var_minus',{},'Cov_plus_minus',{}, ...
                  'E_D',{},'Var_D',{},'Z',{},'status',{},'R_star',{});
    Tmean = 0; Tobs = 0;
    for i = 1:K
        for j = i+1:K
            if i == anchor || j == anchor
                continue
            end
            fp = double(dep' == i) * double(dep == j) - double(dep' == j) * double(dep == i);
            fm = double(arr' == i) * double(arr == j) - double(arr' == j) * double(arr == i);
            if m == 0
                fp = zeros(0); fm = zeros(0);
            end
            dp = sum(fp(upper)); dm = sum(fm(upper));
            ep = sum(fp(upper & ~movable)); em = sum(fm(upper & ~movable));
            if size(B,2) >= 2
                Fp = B' * fp * B; Fm = B' * fm * B;
                Sp = sum(Fp, 2); Sm = sum(Fm, 2);
                vp = (0.5*sum(Fp(:).^2) + Sp'*Sp)/3;
                vm = (0.5*sum(Fm(:).^2) + Sm'*Sm)/3;
                cv = (0.5*sum(Fp(:).*Fm(:)) + Sp'*Sm)/3;
            else
                vp = 0; vm = 0; cv = 0;
            end
            hp = sum(dep == i)*sum(dep == j); hm = sum(arr == i)*sum(arr == j);
            vD = vp + vm + 2*cv; eD = ep + em;
            if hp + hm == 0
                status = 'zero_support'; z = NaN;
            elseif vD <= 1e-9
                status = 'zero_variance'; z = NaN;
            else
                status = 'ok'; z = (dp + dm - eD)/sqrt(vD);
            end
            r = 0;
            if hp > 0, r = r + dp/(2*hp); end
            if hm > 0, r = r + dm/(2*hm); end
            rows(end+1) = struct('anchor',anchor,'i',i,'j',j,'D_plus',dp,'D_minus',dm, ...
                'H_plus',hp,'H_minus',hm,'E_plus',ep,'E_minus',em,'Var_plus',vp,'Var_minus',vm, ...
                'Cov_plus_minus',cv,'E_D',eD,'Var_D',vD,'Z',z,'status',status,'R_star',r); %#ok<AGROW>
            if hp + hm > 0
                Tmean = Tmean + (vD + eD^2)/(2*(hp+hm));
                Tobs = Tobs + (dp+dm)^2/(2*(hp+hm));
            end
        end
    end
end
