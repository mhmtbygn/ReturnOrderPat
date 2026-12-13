function test_returnorder_moments()
%TEST_RETURNORDER_MOMENTS Checks of returnorder_moments.m (MATLAB/Octave).
% 1) exhaustive enumeration of block orders on small words, orders 1 and 2;
% 2) single-mark variance n_i n_j (n_i+n_j+1)/3; 3) zero support/variance flags;
% 4) reversal law; 5) agreement with the Python reference values in
%    moment_reference.csv / moment_reference_words.txt (written by make_matlab_reference.py).
    here = fileparts(mfilename('fullpath'));
    rand('seed', 11); %#ok<RAND>
    % 1) enumeration
    nchecked = 0;
    words = {'AABACAADAABCAA', 'ABACABACADABA', 'AABAABAACAACAA', 'AADBAADBCAAACAAD', 'BAAADAABDCAABAAC'};
    for w = 1:numel(words)
        x = words{w} - 'A' + 1;
        for order = 1:2
            [pre, blocks, suf] = split_blocks(x, 1, order);
            if numel(blocks) < 2, continue; end
            P = perms(1:numel(blocks));
            rows = returnorder_moments(x, 1, order, 4);
            vals = zeros(size(P,1), 2*numel(rows));
            for p = 1:size(P,1)
                y = [pre, blocks{P(p,:)}, suf];
                for q = 1:numel(rows)
                    [d1, d2] = brute(y, 1, rows(q).i, rows(q).j);
                    vals(p, 2*q-1:2*q) = [d1 d2];
                end
            end
            for q = 1:numel(rows)
                dsum = vals(:,2*q-1) + vals(:,2*q);
                assert(abs(mean(vals(:,2*q-1)) - rows(q).E_plus) < 1e-9);
                assert(abs(var(vals(:,2*q-1),1) - rows(q).Var_plus) < 1e-9);
                assert(abs(var(vals(:,2*q),1) - rows(q).Var_minus) < 1e-9);
                assert(abs(mean(dsum) - rows(q).E_D) < 1e-9);
                assert(abs(var(dsum,1) - rows(q).Var_D) < 1e-9);
            end
            nchecked = nchecked + 1;
        end
    end
    assert(nchecked >= 6);
    % 2) single-mark law
    marks = [2 2 3 2 3 3 4 2 4];
    x = [1, reshape([marks; ones(1,numel(marks))], 1, [])];
    rows = returnorder_moments(x, 1, 1, 4);
    for q = 1:numel(rows)
        ni = sum(marks == rows(q).i); nj = sum(marks == rows(q).j);
        assert(abs(rows(q).Var_plus - ni*nj*(ni+nj+1)/3) < 1e-9);
        assert(abs(rows(q).Var_D - 4*ni*nj*(ni+nj+1)/3) < 1e-9);
    end
    % 3) flags
    rows = returnorder_moments('ABABABA' - 'A' + 1, 1, 1, 3);
    assert(strcmp(rows(1).status, 'zero_support') && isnan(rows(1).Z));
    rows = returnorder_moments('AABACAA' - 'A' + 1, 1, 2, 3);
    assert(strcmp(rows(1).status, 'zero_variance') && isnan(rows(1).Z));
    % 4) reversal
    for t = 1:50
        x = randi(5, 1, 80);
        f = returnorder_moments(x, 1, 1, 5); b = returnorder_moments(fliplr(x), 1, 1, 5);
        for q = 1:numel(f)
            assert(b(q).D_plus == -f(q).D_minus && b(q).D_minus == -f(q).D_plus);
            assert(abs(b(q).Var_D - f(q).Var_D) < 1e-9);
        end
    end
    % 5) Python reference
    ref = csvread(fullfile(here, 'moment_reference.csv'), 1, 0);
    fid = fopen(fullfile(here, 'moment_reference_words.txt'));
    wordsRef = {};
    line = fgetl(fid);
    while ischar(line)
        wordsRef{end+1} = str2num(line); %#ok<AGROW,ST2NM>
        line = fgetl(fid);
    end
    fclose(fid);
    worst = 0;
    for r = 1:size(ref,1)
        w = wordsRef{ref(r,1)+1};
        rows = returnorder_moments(w, ref(r,3), ref(r,4), ref(r,2));
        q = find([rows.i] == ref(r,5) & [rows.j] == ref(r,6));
        got = [rows(q).D_plus rows(q).D_minus rows(q).H_plus rows(q).H_minus rows(q).E_D rows(q).Var_D rows(q).Cov_plus_minus];
        worst = max(worst, max(abs(got - ref(r,7:13))));
        if isnan(ref(r,14))
            assert(isnan(rows(q).Z));
        else
            worst = max(worst, abs(rows(q).Z - ref(r,14)));
        end
    end
    assert(worst < 1e-8);
    fprintf('MATLAB returnorder_moments checks passed (%d reference rows, max abs diff %.3g).\n', size(ref,1), worst);
end

function [pre, blocks, suf] = split_blocks(x, a, order)
    if order == 1
        cuts = find(x == a);
    else
        cuts = find(x(1:end-1) == a & x(2:end) == a) + 1;
    end
    blocks = {};
    if numel(cuts) < 2
        pre = x; suf = []; return
    end
    pre = x(1:cuts(1)); suf = x(cuts(end)+1:end);
    for c = 1:numel(cuts)-1
        blocks{end+1} = x(cuts(c)+1:cuts(c+1)); %#ok<AGROW>
    end
end

function [dp, dm] = brute(x, a, i, j)
    v = find(x == a); dep = []; arr = [];
    for u = 1:numel(v)-1
        if v(u+1) - v(u) > 1
            dep(end+1) = x(v(u)+1); arr(end+1) = x(v(u+1)-1); %#ok<AGROW>
        end
    end
    dp = sgn(dep, i, j); dm = sgn(arr, i, j);
end

function d = sgn(e, i, j)
    d = 0;
    for u = 1:numel(e)
        for v = u+1:numel(e)
            d = d + (e(u) == i && e(v) == j) - (e(u) == j && e(v) == i);
        end
    end
end
