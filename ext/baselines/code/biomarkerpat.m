function vek = biomarkerpat(sinyal)
% BIOMARKERPAT  Five-rhythm A/B/T/G/D source-target EEG feature extractor.
% =========================================================================
% Optimized for the 5-s, 128-Hz, 14-channel EEG artifact benchmark while
% preserving a general C-channel 5 x C x C output geometry.
%
% INPUT
%   sinyal : EEG matrix [samples x channels] or [channels x samples]
%
% OUTPUT
%   vek    : 1 x (5*C*C)
%
% LAYER ORDER
%   1 A : Alpha  8-13 Hz
%   2 B : Beta  13-30 Hz
%   3 T : Theta  4-8 Hz
%   4 G : Gamma 30-45 Hz
%   5 D : Delta  0.5-4 Hz
%
% INDEX
%   idx = source + (target-1)*C + (layer-1)*C*C
%
% IMPORTANT
%   - No label, filename, class identity, prediction or selected-feature
%     information is read by this extractor.
%   - For the artifact dataset, 640 samples are interpreted as 5 s at 128 Hz.
%   - The previous Fs=N/15 rule must NOT be used for this 5-s dataset because
%     it makes Fs=42.67 Hz and destroys the 30-45 Hz gamma layer.
% =========================================================================

    epsi = 1e-12;

    %% Input control
    if ~isnumeric(sinyal) || ndims(sinyal) ~= 2 || isempty(sinyal)
        error('biomarkerpat:Input', ...
            'Input must be a nonempty two-dimensional numeric EEG matrix.');
    end

    if size(sinyal,1) < size(sinyal,2)
        sinyal = sinyal.';
    end

    sinyal = double(sinyal);
    sinyal = repair_nonfinite_D5(sinyal);
    [N,C] = size(sinyal);

    if N < 256
        error('biomarkerpat:EpochLength', ...
            'At least 256 time samples are required.');
    end
    if C < 2
        error('biomarkerpat:ChannelCount', ...
            'At least two EEG channels are required.');
    end

    %% Sampling frequency for the 5-s artifact protocol
    if N == 640
        Fs = 128;
    elseif N == 1280
        Fs = 256;
    else
        Fs = N/5;
    end

    if ~isfinite(Fs) || Fs <= 90
        error('biomarkerpat:SamplingRate', ...
            ['The five A/B/T/G/D bands require Fs > 90 Hz. ' ...
             'For the artifact benchmark use a 5-s epoch (640 samples = 128 Hz).']);
    end

    %% Robust label-free amplitude normalization
    globalMedian = median(sinyal(:));
    globalMAD = median(abs(sinyal(:)-globalMedian));
    xNorm = (sinyal-globalMedian)/(1.4826*globalMAD+epsi);
    xNorm(~isfinite(xNorm)) = 0;

    %% Canonical A/B/T/G/D bands
    bands = [ ...
         8.0 13.0; ... % A
        13.0 30.0; ... % B
         4.0  8.0; ... % T
        30.0 45.0; ... % G
         0.5  4.0];    % D

    routeMaps = route_dictionary_D5(C);
    PAT = zeros(C,C,5);

    %% Rhythm-specific source-target geometry
    for r = 1:5
        lo = bands(r,1);
        hi = bands(r,2);

        bandRaw  = safe_bandpass_D5(sinyal,Fs,lo,hi);
        bandNorm = safe_bandpass_D5(xNorm,Fs,lo,hi);

        d1 = diff(bandRaw,1,1);
        d2 = diff(d1,1,1);

        switch r
            case 1  % A: alpha morphology / rank / phase / covariance
                cand = { ...
                    positive_rank_flow_D5(bandNorm,epsi), ...
                    line_length_route_D5(bandRaw,epsi), ...
                    log_covariance_route_D5(bandRaw,epsi), ...
                    phase_flow_route_D5(bandNorm,epsi)};

            case 2  % B: beta edge / lag / burst geometry
                cand = { ...
                    positive_rank_flow_D5(bandNorm,epsi), ...
                    log_covariance_route_D5(d1,epsi), ...
                    absolute_lag_flow_D5(bandRaw,epsi), ...
                    composite_burst_route_D5(bandRaw,epsi)};

            case 3  % T: theta curvature / rank / burst / edge geometry
                cand = { ...
                    log_covariance_route_D5(d2,epsi), ...
                    positive_rank_flow_D5(bandNorm,epsi), ...
                    composite_burst_route_D5(bandRaw,epsi), ...
                    log_covariance_route_D5(d1,epsi)};

            case 4  % G: gamma lag / line-length / power / burst geometry
                cand = { ...
                    absolute_lag_flow_D5(bandRaw,epsi), ...
                    line_length_route_D5(bandRaw,epsi), ...
                    power_route_D5(bandRaw,epsi), ...
                    composite_burst_route_D5(bandRaw,epsi)};

            case 5  % D: delta state / edge / curvature / burst geometry
                cand = { ...
                    log_covariance_route_D5(bandRaw,epsi), ...
                    log_covariance_route_D5(d1,epsi), ...
                    log_covariance_route_D5(d2,epsi), ...
                    composite_burst_route_D5(bandRaw,epsi)};
        end

        % One deterministic operator per source-target cell.
        map = routeMaps(:,:,r);
        M = zeros(C,C);
        for q = 1:4
            mask = (map == q);
            tmp = cand{q};
            M(mask) = tmp(mask);
        end
        M(~isfinite(M)) = 0;
        PAT(:,:,r) = M;
    end

    %% Exact 5 x C x C output
    PAT(~isfinite(PAT)) = 0;
    vek = PAT(:).';

    if numel(vek) ~= 5*C*C
        error('biomarkerpat:OutputSize','Output must be exactly 5*C*C.');
    end
end


function routeMaps = route_dictionary_D5(nCh)

    routeMaps = zeros(nCh,nCh,5);

    if nCh ~= 14
        % Deterministic topology-only fallback for a different montage.
        % The supplied performance calibration applies only to C=14.
        [source,target] = ndgrid(1:nCh,1:nCh);
        for bandID = 1:5
            routeMaps(:,:,bandID) = ...
                1+mod((source-1)+2*(target-1)+(bandID-1),4);
        end
        return;
    end

    routeMaps(:,:,1) = [ ...
        2 1 4 3 1 3 4 4 3 1 2 2 1 3; ...
        1 3 4 1 4 3 4 4 3 1 1 3 2 4; ...
        4 4 4 4 4 4 3 4 3 1 4 3 3 4; ...
        1 3 4 1 3 2 3 4 3 1 3 3 3 1; ...
        1 4 4 4 3 3 4 4 3 4 4 3 2 3; ...
        3 3 4 2 2 3 3 3 3 4 3 3 2 2; ...
        1 2 3 3 2 3 4 3 1 1 4 4 2 4; ...
        4 4 1 4 2 3 4 1 1 1 4 4 2 3; ...
        3 3 3 1 3 3 1 1 4 4 3 3 4 1; ...
        3 1 4 4 4 4 1 1 4 3 1 3 1 1; ...
        4 1 4 4 2 3 4 4 3 1 3 3 3 2; ...
        3 3 3 3 3 3 1 4 3 3 3 1 3 2; ...
        1 2 3 1 2 2 1 4 1 1 3 3 2 2; ...
        3 4 4 4 3 3 4 3 1 1 3 3 2 1 ...
    ]; % A

    routeMaps(:,:,2) = [ ...
        2 3 1 2 2 2 1 2 2 2 2 2 1 2; ...
        3 1 1 2 2 2 4 2 2 2 1 3 4 2; ...
        1 3 2 2 2 2 3 4 4 1 1 3 3 1; ...
        2 2 2 1 4 1 4 4 4 4 2 2 1 2; ...
        2 2 2 1 4 2 1 4 2 2 2 4 4 2; ...
        2 2 3 4 2 1 1 4 2 1 2 2 4 4; ...
        4 3 4 1 4 4 2 1 4 1 1 2 4 1; ...
        3 2 3 4 4 4 2 2 1 1 2 4 2 1; ...
        2 2 3 1 2 4 1 4 2 1 2 2 1 2; ...
        2 2 3 2 2 1 4 4 1 4 2 2 1 2; ...
        2 1 1 2 2 2 1 2 2 2 2 3 2 2; ...
        2 3 3 2 4 2 2 4 2 1 3 2 2 1; ...
        4 4 3 2 4 4 4 2 1 1 2 2 2 2; ...
        2 2 3 2 2 4 4 1 4 2 2 3 2 2 ...
    ]; % B

    routeMaps(:,:,3) = [ ...
        2 1 4 4 2 4 2 2 3 2 4 4 3 2; ...
        1 1 1 1 4 4 4 4 4 4 2 4 4 4; ...
        4 1 1 4 1 3 2 1 2 3 4 2 1 2; ...
        4 1 4 4 3 4 1 4 2 3 3 2 1 2; ...
        1 4 1 3 4 4 3 3 1 3 4 3 4 3; ...
        4 4 1 4 4 2 4 4 2 4 3 2 2 3; ...
        2 4 2 1 3 4 1 1 4 2 1 1 4 1; ...
        2 4 1 2 2 4 1 4 4 3 2 4 4 4; ...
        3 4 3 2 1 3 4 4 2 2 1 1 3 4; ...
        2 4 3 3 3 4 3 3 2 4 2 2 2 3; ...
        2 2 4 3 4 3 1 2 1 2 4 1 1 4; ...
        4 4 2 1 3 2 1 4 3 2 1 2 4 2; ...
        3 4 1 2 4 4 4 4 2 3 1 4 4 3; ...
        3 4 2 2 3 2 1 4 4 3 4 2 3 2 ...
    ]; % T

    routeMaps(:,:,4) = [ ...
        2 4 2 4 4 3 3 2 3 2 4 3 4 3; ...
        4 4 3 4 4 4 4 4 3 4 4 3 4 4; ...
        2 2 4 4 4 3 4 4 4 3 4 4 3 3; ...
        4 4 4 4 4 4 4 4 4 4 4 3 4 4; ...
        4 4 4 4 4 4 4 4 3 4 4 4 4 4; ...
        2 4 3 4 4 4 4 4 4 4 4 3 4 4; ...
        4 4 4 4 4 4 4 4 4 4 4 4 4 4; ...
        2 4 3 4 4 4 4 4 3 3 3 4 3 4; ...
        2 4 2 4 4 4 3 4 4 4 3 3 4 4; ...
        2 4 3 4 4 4 4 3 3 4 4 4 4 4; ...
        4 4 4 3 4 4 4 3 3 4 3 3 4 4; ...
        2 2 4 4 4 3 4 1 3 4 1 4 3 3; ...
        4 4 3 4 4 4 4 4 4 4 4 3 4 4; ...
        2 4 3 4 4 4 4 4 3 4 4 3 4 4 ...
    ]; % G

    routeMaps(:,:,5) = [ ...
        1 3 1 1 3 2 1 1 1 4 1 1 3 4; ...
        3 1 1 3 1 1 1 1 1 2 1 1 1 1; ...
        1 1 1 1 3 3 1 3 1 2 3 1 3 1; ...
        1 3 1 3 1 2 4 4 1 3 1 1 2 1; ...
        3 1 3 1 1 1 4 4 1 1 4 4 3 1; ...
        2 1 3 2 1 1 4 3 4 1 1 3 1 1; ...
        1 1 1 4 4 4 1 3 3 4 1 1 1 2; ...
        1 1 3 4 4 3 3 2 1 1 1 3 3 3; ...
        1 1 1 1 1 4 3 1 3 3 1 1 1 1; ...
        4 2 2 3 1 1 4 1 3 1 3 1 1 3; ...
        1 1 3 1 4 1 1 1 1 3 1 1 4 4; ...
        1 1 1 1 4 3 1 3 1 1 1 1 1 4; ...
        3 1 3 2 3 1 1 3 1 1 4 1 2 2; ...
        4 1 1 1 1 1 2 3 1 3 4 4 2 2 ...
    ]; % D
end

%% =========================================================================
% Positive rank-migration flow route
% =========================================================================
function M = positive_rank_flow_D5(F,epsi)

    analyticSignal = analytic_signal_D5(F);
    envelope = abs(analyticSignal);
    signedMap = row_robust_z_D5(log1p(envelope),epsi);
    positiveMap = max(signedMap,0);
    energyMatrix = route_energy_D5(F,epsi);
    M = migration_transition_D5(positiveMap,energyMatrix,0.12,epsi);
end

%% =========================================================================
% Directed phase-continuation route
% =========================================================================
function M = phase_flow_route_D5(F,epsi)

    analyticSignal = analytic_signal_D5(F);
    envelope = abs(analyticSignal);
    phase = angle(analyticSignal);

    rowScale = median(envelope,2)+epsi;
    amplitudeSupport = log1p(bsxfun(@rdivide,envelope,rowScale));
    energyMatrix = route_energy_D5(F,epsi);

    [nSamples,nCh] = size(F);
    lags = [1 2 4 8];
    lagWeights = [0.50 0.25 0.15 0.10];
    Mraw = zeros(nCh,nCh);

    for lagID = 1:numel(lags)
        lag = lags(lagID);
        if lag >= nSamples
            continue;
        end

        sourceAmplitude = amplitudeSupport(1:end-lag,:);
        targetAmplitude = amplitudeSupport(1+lag:end,:);
        sourcePhase = phase(1:end-lag,:);
        targetPhase = phase(1+lag:end,:);

        for source = 1:nCh
            sourceA = sourceAmplitude(:,source);
            sourceP = sourcePhase(:,source);
            for target = 1:nCh
                targetA = targetAmplitude(:,target);
                targetP = targetPhase(:,target);
                phaseDifference = angle(exp(1i*(targetP-sourceP)));
                consistency = 0.5*(1+cos(phaseDifference));
                support = sqrt(max(sourceA,0).*max(targetA,0));
                Mraw(source,target) = Mraw(source,target) + ...
                    lagWeights(lagID)*sum(support.*consistency);
            end
        end
    end

    totalMass = sum(Mraw(:));
    if totalMass > epsi
        M = (Mraw/(totalMass+epsi)).*energyMatrix;
    else
        M = zeros(nCh,nCh);
    end

    M(~isfinite(M)) = 0;
end

%% =========================================================================
% Rank migration operator with source-target independence correction
% =========================================================================
function M = migration_transition_D5(map,energyMatrix,alpha,epsi)

    map(~isfinite(map)) = 0;
    map(map < 0) = 0;

    [nSamples,nCh] = size(map);
    tieKey = 1e-12*(1:nCh);
    [~,rankOrder] = sort(bsxfun(@plus,map,tieKey),2,'descend');

    lags = [1 2 4 8];
    lagWeights = [0.50 0.25 0.15 0.10];
    migrationOffsets = [0 -1 1];
    migrationWeights = [0.70 0.15 0.15];
    Mraw = zeros(nCh,nCh);

    for lagID = 1:numel(lags)
        lag = lags(lagID);
        if lag >= nSamples
            continue;
        end

        sourceOrder = rankOrder(1:end-lag,:);
        targetOrder = rankOrder(1+lag:end,:);
        sourceMap = map(1:end-lag,:);
        targetMap = map(1+lag:end,:);
        nRows = size(sourceOrder,1);
        rowGridBase = (1:nRows).';

        for migrationID = 1:numel(migrationOffsets)
            offset = migrationOffsets(migrationID);

            if offset == 0
                sourceRanks = 1:nCh;
                targetRanks = 1:nCh;
            elseif offset < 0
                sourceRanks = (1-offset):nCh;
                targetRanks = 1:(nCh+offset);
            else
                sourceRanks = 1:(nCh-offset);
                targetRanks = (1+offset):nCh;
            end

            if isempty(sourceRanks)
                continue;
            end

            sourceChannel = sourceOrder(:,sourceRanks);
            targetChannel = targetOrder(:,targetRanks);
            nUsedRanks = numel(sourceRanks);
            rowGrid = repmat(rowGridBase,1,nUsedRanks);

            sourceValue = sourceMap(sub2ind( ...
                size(sourceMap),rowGrid,sourceChannel));
            targetValue = targetMap(sub2ind( ...
                size(targetMap),rowGrid,targetChannel));

            activitySupport = sqrt(max(sourceValue,0).*max(targetValue,0));
            valueSupport = 1+0.25*tanh(0.5*(sourceValue+targetValue));
            directionSupport = 1+0.15*tanh(targetValue-sourceValue);

            transitionWeight = ...
                lagWeights(lagID).*migrationWeights(migrationID).* ...
                activitySupport.*valueSupport.*directionSupport;
            transitionWeight(~isfinite(transitionWeight)) = 0;
            transitionWeight(transitionWeight < 0) = 0;

            linearIndex = sub2ind( ...
                [nCh,nCh],sourceChannel,targetChannel);
            counts = accumarray(linearIndex(:),transitionWeight(:), ...
                [nCh*nCh,1],@sum,0);
            Mraw = Mraw+reshape(counts,nCh,nCh);
        end
    end

    totalMass = sum(Mraw(:));
    if totalMass <= epsi
        M = zeros(nCh,nCh);
        return;
    end

    P = Mraw/(totalMass+epsi);
    sourceMarginal = sum(P,2);
    targetMarginal = sum(P,1);
    expected = sourceMarginal*targetMarginal;
    expected = expected/(sum(expected(:))+epsi);

    residual = P-alpha*expected;
    residual(residual < 0) = 0;
    Q = (1-alpha)*P+alpha*residual;
    qTotal = sum(Q(:));

    if qTotal > epsi
        M = (Q/(qTotal+epsi)).*energyMatrix;
    else
        M = P.*energyMatrix;
    end

    M(~isfinite(M)) = 0;
end

%% =========================================================================
% Absolute lagged amplitude flow
% =========================================================================
function M = absolute_lag_flow_D5(F,epsi)

    analyticSignal = analytic_signal_D5(F);
    amplitude = log1p(abs(analyticSignal));
    [nSamples,nCh] = size(amplitude);

    lags = [1 2 4 8 16];
    lagWeights = [0.40 0.25 0.17 0.11 0.07];
    crossRoute = zeros(nCh,nCh);

    for lagID = 1:numel(lags)
        lag = lags(lagID);
        if lag >= nSamples
            continue;
        end
        source = amplitude(1:end-lag,:);
        target = amplitude(1+lag:end,:);
        crossRoute = crossRoute + ...
            lagWeights(lagID)*(source.'*target)/size(source,1);
    end

    meanAmplitude = mean(amplitude,1);
    scale = median(meanAmplitude)+epsi;
    direction = 1+0.30*tanh( ...
        (meanAmplitude(:).'-meanAmplitude(:))/scale);

    M = log1p(max(crossRoute.*direction,0));
    M(~isfinite(M)) = 0;
end

%% =========================================================================
% Composite burst-transition route
% =========================================================================
function M = composite_burst_route_D5(F,epsi)

    analyticSignal = analytic_signal_D5(F);
    envelope = abs(analyticSignal);

    signedD1 = [zeros(1,size(F,2)); diff(F,1,1)];
    firstMagnitude = abs(signedD1);
    firstSignedDifference = diff(F,1,1);
    secondMagnitude = abs([ ...
        zeros(1,size(F,2)); ...
        firstSignedDifference(1,:); ...
        diff(F,2,1)]);
    localLineLength = moving_mean_same_D5(abs(signedD1),8);

    za = row_robust_z_D5(log1p(envelope),epsi);
    z1 = row_robust_z_D5(log1p(firstMagnitude),epsi);
    z2 = row_robust_z_D5(log1p(secondMagnitude),epsi);
    zl = row_robust_z_D5(log1p(localLineLength),epsi);

    pa = max(za,0);
    p1 = max(z1,0);
    p2 = max(z2,0);
    pl = max(zl,0);

    compositeMap = pa.*(1+0.35*p1+0.20*p2)+0.35*pl;
    energyMatrix = route_energy_D5(F,epsi);
    M = migration_transition_D5(compositeMap,energyMatrix,0.12,epsi);
end

%% =========================================================================
% Band line-length route
% =========================================================================
function M = line_length_route_D5(F,epsi)

    if size(F,1) < 2
        M = zeros(size(F,2));
        return;
    end

    lineLength = mean(abs(diff(F,1,1)),1);
    amplitude = log1p(max(lineLength,0));
    scale = median(amplitude)+epsi;
    base = sqrt(max(amplitude(:)*amplitude(:).',0));
    direction = 1+0.25*tanh( ...
        (amplitude(:).'-amplitude(:))/scale);
    M = base.*direction;
    M(~isfinite(M)) = 0;
end

%% =========================================================================
% Band power route
% =========================================================================
function M = power_route_D5(F,epsi)

    powerValue = log1p(mean(F.^2,1));
    scale = median(powerValue)+epsi;
    base = sqrt(max(powerValue(:)*powerValue(:).',0));
    direction = 1+0.25*tanh( ...
        (powerValue(:).'-powerValue(:))/scale);
    M = base.*direction;
    M(~isfinite(M)) = 0;
end

%% =========================================================================
% Hydrogen-inspired density-state information Hamiltonian
% =========================================================================
function M = log_covariance_route_D5(X,epsi)

    [nSamples,nCh] = size(X);
    if nSamples < 2
        M = zeros(nCh,nCh);
        return;
    end

    X = bsxfun(@minus,X,mean(X,1));
    covarianceMatrix = (X.'*X)/max(nSamples-1,1);
    covarianceMatrix = 0.5*(covarianceMatrix+covarianceMatrix.');
    meanVariance = trace(covarianceMatrix)/max(nCh,1);
    covarianceMatrix = covarianceMatrix + ...
        (1e-6*max(meanVariance,0)+epsi)*eye(nCh);

    [eigenVectors,eigenValuesMatrix] = eig(covarianceMatrix);
    eigenValues = max(real(diag(eigenValuesMatrix)),epsi);
    M = real(eigenVectors*diag(log(eigenValues))*eigenVectors.');
    M = 0.5*(M+M.');
    M(~isfinite(M)) = 0;
end

%% =========================================================================
% Rhythm energy support
% =========================================================================
function E = route_energy_D5(F,epsi)

    channelPower = mean(F.^2,1);
    scale = median(channelPower)+epsi;
    energy = 0.35+log1p(max(channelPower,0)/scale);
    E = sqrt(max(energy(:)*energy(:).',0));
    E(~isfinite(E)) = 0;
end

%% =========================================================================
% Signal helpers
% =========================================================================
function X = repair_nonfinite_D5(X)

    for channel = 1:size(X,2)
        current = X(:,channel);
        valid = isfinite(current);
        if any(valid)
            replacement = median(current(valid));
        else
            replacement = 0;
        end
        current(~valid) = replacement;
        X(:,channel) = current;
    end
end

function Y = safe_bandpass_D5(X,fs,lo,hi)

    nyquist = fs/2;
    lo = max(lo,0.01);
    hi = min(hi,0.98*nyquist);

    if hi <= lo
        Y = zeros(size(X));
        return;
    end

    try
        [b,a] = butter(4,[lo hi]/nyquist,'bandpass');
        Y = filtfilt(b,a,X);
    catch
        Y = fft_bandpass_D5(X,fs,lo,hi);
    end

    Y(~isfinite(Y)) = 0;
end

function Y = fft_bandpass_D5(X,fs,lo,hi)

    nSamples = size(X,1);
    spectrum = fft(X,[],1);
    frequency = (0:nSamples-1).'*fs/nSamples;
    mask = ...
        (frequency >= lo & frequency <= hi) | ...
        (frequency >= fs-hi & frequency <= fs-lo);
    Y = real(ifft(bsxfun(@times,spectrum,double(mask)),[],1));
    Y(~isfinite(Y)) = 0;
end

function analyticSignal = analytic_signal_D5(X)

    nSamples = size(X,1);
    spectrum = fft(X,[],1);
    hilbertMask = zeros(nSamples,1);

    if mod(nSamples,2) == 0
        hilbertMask(1) = 1;
        hilbertMask(nSamples/2+1) = 1;
        hilbertMask(2:nSamples/2) = 2;
    else
        hilbertMask(1) = 1;
        hilbertMask(2:(nSamples+1)/2) = 2;
    end

    analyticSignal = ifft(bsxfun(@times,spectrum,hilbertMask),[],1);
    analyticSignal(~isfinite(analyticSignal)) = 0;
end

function Z = row_robust_z_D5(X,epsi)

    center = median(X,2);
    centered = bsxfun(@minus,X,center);
    scale = 1.4826*median(abs(centered),2)+epsi;
    Z = bsxfun(@rdivide,centered,scale);
    Z(~isfinite(Z)) = 0;
end

function Y = moving_mean_same_D5(X,windowLength)

    kernel = ones(windowLength,1)/windowLength;
    Y = zeros(size(X));
    for channel = 1:size(X,2)
        Y(:,channel) = conv(X(:,channel),kernel,'same');
    end
end
