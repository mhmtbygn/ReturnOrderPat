function [words, power] = returnorder_eeg(x, hop, fs)
%RETURNORDER_EEG Symbol and power branches for time-by-channel EEG.
% The archive format is channel-by-time. Pass data.' to this function.
    if nargin < 2
        hop = 4;
    end
    if nargin < 3
        fs = 128;
    end
    validateattributes(x, {'numeric'}, {'2d','finite','real','nonempty','ncols',14});
    validateattributes(hop, {'numeric'}, {'scalar','integer','positive'});
    if mod(size(x,1),hop) ~= 0
        error('EEG length must be divisible by hop.');
    end
    bands = [1 4;4 8;8 13;13 30;30 45];
    atlas = {1:4,11:14,5,10,6:7,8:9};
    n = size(x,1);
    bins = 0:n-1;
    f = min(bins,n-bins).'*(fs/n);
    spectrum = fft(x-mean(x,1),[],1);
    words = zeros(size(bands,1),n/hop);
    power = zeros(size(bands,1),14);
    for b = 1:size(bands,1)
        mask = f >= bands(b,1) & f < bands(b,2);
        amplitude = real(ifft(spectrum.*mask,[],1));
        sampleEnergy = reshape(amplitude.^2,hop,[],14);
        blocks = reshape(mean(sampleEnergy,1),n/hop,14);
        e = zeros(n/hop,numel(atlas));
        for a = 1:numel(atlas)
            e(:,a) = mean(blocks(:,atlas{a}),2);
        end
        [~, idx] = max(e,[],2);
        words(b,:) = idx.';
        power(b,:) = log(mean(blocks,1)+1e-12);
    end
end
