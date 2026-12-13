function [surrogate, numBlocks] = returnorder_permute(word, anchor, order)
%RETURNORDER_PERMUTE Shuffle complete excursions between matching contexts.
    validateattributes(order, {'numeric'}, {'scalar','integer','>=',1,'<=',2});
    word = reshape(word,1,[]);
    if order == 1
        cuts = find(word == anchor);
    else
        cuts = find(word(1:end-1)==anchor & word(2:end)==anchor)+1;
    end
    numBlocks = max(numel(cuts)-1,0);
    surrogate = word;
    if numBlocks < 2
        return
    end
    cursor = cuts(1)+1;
    for p = randperm(numBlocks)
        source = word(cuts(p)+1:cuts(p+1));
        stop = cursor + numel(source)-1;
        surrogate(cursor:stop) = source;
        cursor = stop+1;
    end
end
