function vek=BioTWavePat(sinyal)
% TinyTWavePat
% =========================================================================
% Irem-Hoca rhythm-layer version of TinyTWavePat.
%
% Input:
%   sinyal : EEG signal matrix [samples x channels] or [channels x samples]
%
% Output:
%   vek    : final feature vector obtained by vectorizing transition tables
%            with mats(:)'.
%
% Segment rule:
%   EEG segments are assumed to be 15 seconds long.
%   Therefore:
%       fs = nSamples / 15
%
% Layer order:
%   01 Alpha
%   02 Beta
%   03 Gamma
%   04 Theta
%   05 Delta
%   06 Alpha-Beta
%   07 Alpha-Theta
%   08 Alpha-Delta
%   09 Gamma-Alpha
%   10 Gamma-Beta
%   11 Gamma-Theta
%   12 Gamma-Delta
%   13 Theta-Delta
%   14 Theta-Alpha
%   15 Theta-Beta
%   16 Beta-Alpha
%   17 Beta-Theta
%   18 Beta-Gamma
%   19 Beta-Delta
%   20 Alpha-Gamma
%
% Note:
%   Gamma-Alpha was repeated in the requested list.
%   It is included once to avoid duplicate features.
%
% Feature size:
%   20 * C * C
%
% Explainable feature index:
%   featureIndex = sourceChannel + (targetChannel-1)*C + (layer-1)*C*C
% =========================================================================

epsi = 1e-10;

%% ------------------------------------------------------------------------
% Size control
% -------------------------------------------------------------------------
[nSamples, nCh] = size(sinyal);

if nSamples < nCh
    sinyal = sinyal';
    [nSamples, nCh] = size(sinyal);
end

if nSamples <= 128
    error('Signal length is too short for TinyTWavePat.');
end

sinyal = double(sinyal);
sinyal(~isfinite(sinyal)) = 0;

%% ------------------------------------------------------------------------
% Automatic sampling frequency
% -------------------------------------------------------------------------
segmentDurationSec = 15;
fs = nSamples / segmentDurationSec;

%% ------------------------------------------------------------------------
% Robust global normalization
% -------------------------------------------------------------------------
sinyal = robust_global_z_TinyTWavePat(sinyal, epsi);

%% ------------------------------------------------------------------------
% EEG band extraction
% -------------------------------------------------------------------------
DELTA = bpf_TinyTWavePat(sinyal, fs, 0.5, 4);
THETA = bpf_TinyTWavePat(sinyal, fs, 4,   8);
ALPHA = bpf_TinyTWavePat(sinyal, fs, 8,   13);
BETA  = bpf_TinyTWavePat(sinyal, fs, 13,  30);
GAMMA = bpf_TinyTWavePat(sinyal, fs, 30,  80);

%% ------------------------------------------------------------------------
% Analytic representation
% -------------------------------------------------------------------------
DELTA_H = hilbert(DELTA);
THETA_H = hilbert(THETA);
ALPHA_H = hilbert(ALPHA);
BETA_H  = hilbert(BETA);
GAMMA_H = hilbert(GAMMA);

DELTA_ENV = abs(DELTA_H);
THETA_ENV = abs(THETA_H);
ALPHA_ENV = abs(ALPHA_H);
BETA_ENV  = abs(BETA_H);
GAMMA_ENV = abs(GAMMA_H);

DELTA_PHI = angle(DELTA_H);
THETA_PHI = angle(THETA_H);
ALPHA_PHI = angle(ALPHA_H);
BETA_PHI  = angle(BETA_H);
GAMMA_PHI = angle(GAMMA_H);

DELTA_ENV(~isfinite(DELTA_ENV)) = 0;
THETA_ENV(~isfinite(THETA_ENV)) = 0;
ALPHA_ENV(~isfinite(ALPHA_ENV)) = 0;
BETA_ENV(~isfinite(BETA_ENV))   = 0;
GAMMA_ENV(~isfinite(GAMMA_ENV)) = 0;

%% ------------------------------------------------------------------------
% Transition settings
% -------------------------------------------------------------------------
lags = [1, 2, 4, 8];
lagW = [0.50, 0.25, 0.15, 0.10];

if nSamples <= max(lags) + 64
    error('Signal length is too short after lag control for TinyTWavePat.');
end

%% ------------------------------------------------------------------------
% Layer allocation
% -------------------------------------------------------------------------
nLayers = 20;
mats = zeros(nCh, nCh, nLayers);

%% ------------------------------------------------------------------------
% Layers 1-5: Single-band transition tables
% -------------------------------------------------------------------------
mats(:,:,1) = make_transition_table_TinyTWavePat( ...
    ALPHA_ENV, nCh, lags, lagW, 0.12, epsi);

mats(:,:,2) = make_transition_table_TinyTWavePat( ...
    BETA_ENV, nCh, lags, lagW, 0.12, epsi);

mats(:,:,3) = make_transition_table_TinyTWavePat( ...
    GAMMA_ENV, nCh, lags, lagW, 0.12, epsi);

mats(:,:,4) = make_transition_table_TinyTWavePat( ...
    THETA_ENV, nCh, lags, lagW, 0.12, epsi);

mats(:,:,5) = make_transition_table_TinyTWavePat( ...
    DELTA_ENV, nCh, lags, lagW, 0.12, epsi);

%% ------------------------------------------------------------------------
% Layers 6-20: Directional cross-rhythm transition maps
% -------------------------------------------------------------------------
AB = directed_wave_map_TinyTWavePat( ...
    ALPHA_ENV, BETA_ENV, ALPHA_PHI, BETA_PHI, epsi);

AT = directed_wave_map_TinyTWavePat( ...
    ALPHA_ENV, THETA_ENV, ALPHA_PHI, THETA_PHI, epsi);

AD = directed_wave_map_TinyTWavePat( ...
    ALPHA_ENV, DELTA_ENV, ALPHA_PHI, DELTA_PHI, epsi);

GA = directed_wave_map_TinyTWavePat( ...
    GAMMA_ENV, ALPHA_ENV, GAMMA_PHI, ALPHA_PHI, epsi);

GB = directed_wave_map_TinyTWavePat( ...
    GAMMA_ENV, BETA_ENV, GAMMA_PHI, BETA_PHI, epsi);

GT = directed_wave_map_TinyTWavePat( ...
    GAMMA_ENV, THETA_ENV, GAMMA_PHI, THETA_PHI, epsi);

GD = directed_wave_map_TinyTWavePat( ...
    GAMMA_ENV, DELTA_ENV, GAMMA_PHI, DELTA_PHI, epsi);

TD = directed_wave_map_TinyTWavePat( ...
    THETA_ENV, DELTA_ENV, THETA_PHI, DELTA_PHI, epsi);

TA = directed_wave_map_TinyTWavePat( ...
    THETA_ENV, ALPHA_ENV, THETA_PHI, ALPHA_PHI, epsi);

TB = directed_wave_map_TinyTWavePat( ...
    THETA_ENV, BETA_ENV, THETA_PHI, BETA_PHI, epsi);

BA = directed_wave_map_TinyTWavePat( ...
    BETA_ENV, ALPHA_ENV, BETA_PHI, ALPHA_PHI, epsi);

BT = directed_wave_map_TinyTWavePat( ...
    BETA_ENV, THETA_ENV, BETA_PHI, THETA_PHI, epsi);

BG = directed_wave_map_TinyTWavePat( ...
    BETA_ENV, GAMMA_ENV, BETA_PHI, GAMMA_PHI, epsi);

BD = directed_wave_map_TinyTWavePat( ...
    BETA_ENV, DELTA_ENV, BETA_PHI, DELTA_PHI, epsi);

AG = directed_wave_map_TinyTWavePat( ...
    ALPHA_ENV, GAMMA_ENV, ALPHA_PHI, GAMMA_PHI, epsi);

%% ------------------------------------------------------------------------
% Cross-rhythm transition tables
% -------------------------------------------------------------------------
mats(:,:,6)  = make_transition_table_TinyTWavePat(AB, nCh, lags, lagW, 0.14, epsi);
mats(:,:,7)  = make_transition_table_TinyTWavePat(AT, nCh, lags, lagW, 0.14, epsi);
mats(:,:,8)  = make_transition_table_TinyTWavePat(AD, nCh, lags, lagW, 0.14, epsi);
mats(:,:,9)  = make_transition_table_TinyTWavePat(GA, nCh, lags, lagW, 0.14, epsi);
mats(:,:,10) = make_transition_table_TinyTWavePat(GB, nCh, lags, lagW, 0.14, epsi);
mats(:,:,11) = make_transition_table_TinyTWavePat(GT, nCh, lags, lagW, 0.14, epsi);
mats(:,:,12) = make_transition_table_TinyTWavePat(GD, nCh, lags, lagW, 0.14, epsi);
mats(:,:,13) = make_transition_table_TinyTWavePat(TD, nCh, lags, lagW, 0.14, epsi);
mats(:,:,14) = make_transition_table_TinyTWavePat(TA, nCh, lags, lagW, 0.14, epsi);
mats(:,:,15) = make_transition_table_TinyTWavePat(TB, nCh, lags, lagW, 0.14, epsi);
mats(:,:,16) = make_transition_table_TinyTWavePat(BA, nCh, lags, lagW, 0.14, epsi);
mats(:,:,17) = make_transition_table_TinyTWavePat(BT, nCh, lags, lagW, 0.14, epsi);
mats(:,:,18) = make_transition_table_TinyTWavePat(BG, nCh, lags, lagW, 0.14, epsi);
mats(:,:,19) = make_transition_table_TinyTWavePat(BD, nCh, lags, lagW, 0.14, epsi);
mats(:,:,20) = make_transition_table_TinyTWavePat(AG, nCh, lags, lagW, 0.14, epsi);

%% ------------------------------------------------------------------------
% Final normalization and vectorization
% -------------------------------------------------------------------------
mats(~isfinite(mats)) = 0;

for k = 1:nLayers
    M = mats(:,:,k);
    M(~isfinite(M)) = 0;

    s = sum(M(:));
    if s > 0
        M = M / s;
    end

    M(~isfinite(M)) = 0;
    mats(:,:,k) = M;
end

vek = mats(:)';
vek(~isfinite(vek)) = 0;

end

%% =========================================================================
% Helper functions
% =========================================================================

function X = robust_global_z_TinyTWavePat(X, epsi)

m = median(X(:));
d = median(abs(X(:) - m));

X = (X - m) / (1.4826 * d + epsi);
X(~isfinite(X)) = 0;

end

function Y = bpf_TinyTWavePat(X, fs, lo, hi)

ord = 4;
nyq = fs / 2;

loN = max(lo / nyq, 1e-4);
hiN = min(hi / nyq, 0.999);

if hiN <= loN
    hiN = min(loN + 0.05, 0.999);
end

Y = zeros(size(X));

try
    [bb, aa] = butter(ord, [loN, hiN], 'bandpass');

    for ch = 1:size(X, 2)
        Y(:,ch) = filtfilt(bb, aa, double(X(:,ch)));
    end
catch
    Y = X;
end

Y(~isfinite(Y)) = 0;

end

function Z = zmap_TinyTWavePat(M, epsi)

mu = mean(M(:));
sg = std(M(:));

Z = (M - mu) / (sg + epsi);
Z(~isfinite(Z)) = 0;

end

function Z = row_robust_z_TinyTWavePat(M, epsi)

medv = median(M, 2);
C = M - medv;

sc = median(abs(C), 2);
sc = 1.4826 * sc + epsi;

Z = C ./ sc;
Z(~isfinite(Z)) = 0;

end

function C = directed_wave_map_TinyTWavePat(Esrc, Etgt, Psrc, Ptgt, epsi)

% Directional rhythm map:
%   source rhythm at time t
%   target rhythm at time t+1
%
% Therefore:
%   Alpha-Beta is not the same as Beta-Alpha.

EtgtLead = [Etgt(2:end,:); Etgt(end,:)];
PtgtLead = [Ptgt(2:end,:); Ptgt(end,:)];

AMP = sqrt(abs(Esrc .* EtgtLead) + epsi);
PHI = cos(Psrc - PtgtLead);

SRC_Z = row_robust_z_TinyTWavePat(Esrc, epsi);
TGT_Z = row_robust_z_TinyTWavePat(EtgtLead, epsi);

DIR = tanh(TGT_Z - SRC_Z);

C = AMP .* PHI .* (1 + 0.25 * DIR);
C = zmap_TinyTWavePat(C, epsi);
C(~isfinite(C)) = 0;

end

function M = make_transition_table_TinyTWavePat(MAP, nCh, lags, lagW, contrastAlpha, epsi)

MAP(~isfinite(MAP)) = 0;
MAP = row_robust_z_TinyTWavePat(MAP, epsi);

R = rank_order_TinyTWavePat(MAP);

M = zeros(nCh, nCh);

for q = 1:numel(lags)
    lag = lags(q);
    M = M + lagW(q) * temporal_transition_TinyTWavePat(R, MAP, nCh, lag);
end

M = transition_contrast_TinyTWavePat(M, contrastAlpha, epsi);

s = sum(M(:));
if s > 0
    M = M / s;
end

M(~isfinite(M)) = 0;

end

function R = rank_order_TinyTWavePat(M)

[n, c] = size(M);
R = zeros(n, c);

tieKey = 1e-12 * (1:c);

for t = 1:n
    [~, ord] = sort(M(t,:) + tieKey, 'descend');
    R(t,:) = ord;
end

end

function M = temporal_transition_TinyTWavePat(R, MAP, nCh, lag)

if size(R, 1) <= lag
    M = zeros(nCh, nCh);
    return;
end

R1 = R(1:end-lag, :);
R2 = R(1+lag:end, :);

Z1 = MAP(1:end-lag, :);
Z2 = MAP(1+lag:end, :);

[n, c] = size(R1);

src = R1(:);
dst = R2(:);

rowID = repmat((1:n)', c, 1);

zSrc = Z1(sub2ind(size(Z1), rowID, src));
zDst = Z2(sub2ind(size(Z2), rowID, dst));

W = 1 + 0.25 * tanh(0.5 * (zSrc + zDst));
W(~isfinite(W)) = 1;
W(W < 0) = 0;

idx = sub2ind([nCh, nCh], src, dst);

M = reshape(accumarray(idx, W, [nCh * nCh, 1]), nCh, nCh);
M(~isfinite(M)) = 0;

end

function M2 = transition_contrast_TinyTWavePat(M, alpha, epsi)

M(~isfinite(M)) = 0;

s = sum(M(:));
if s <= 0
    M2 = M;
    return;
end

P = M / (s + epsi);

rowP = sum(P, 2);
colP = sum(P, 1);

E = rowP * colP;
E = E / (sum(E(:)) + epsi);

R = P - alpha * E;
R(R < 0) = 0;

M2 = (1 - alpha) * P + alpha * R;
M2(~isfinite(M2)) = 0;

end