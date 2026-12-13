function [features, PAT, EEGDNA, metadata] = CodonPat(X, fs)
% CODONPAT  Supplied biomarkerpat D5 core plus rhythm-specific shape codons.
%   features = CodonPat(X, fs)
%   [features, PAT, EEGDNA, metadata] = CodonPat(X, fs)
%   PAT      : C x C x 25 tensor (features = PAT(:)')
%   EEGDNA   : 5 x C struct array of accepted-cycle records and rejected-cycle
%              indicators (computed only when the third output is requested)
%   metadata : sampling rate, channel/rhythm/layer/operator names, route atlas,
%              feature-index mapping, filtering backend and thresholds
%   The first output is identical to the original implementation.
%
% INPUT: samples x channels or channels x samples; longer axis = time.
% fs: ACTUAL sampling rate, >90 Hz; epoch >=1 second; C>=2 and C<=N.
% Do not infer fs from the number of samples. 128 samples at 128 Hz = 1 s.
% OUTPUT: one row, 1 x (25*C*C). All helpers are inside this file.
%
% LAYERS:
%   1:5   ORIGINAL biomarkerpat matrices: Alpha, Beta, Theta, Gamma, Delta.
%   6:9   Alpha shapes; 10:13 Beta; 14:17 Theta; 18:21 Gamma; 22:25 Delta.
%   Each shape group: RiseFall, Sharpness, Burst, Irregularity.
%   Matrices = reshape(features,C,C,25);
%   idx = source + (target-1)*C + (layer-1)*C*C.
%
% BASE: supplied operator formulas, 14-channel atlas, generic channel
% fallback, amplitude normalization and nonfinite repair are retained.
% Phase-flow sums use the algebraically equivalent matrix-product form.
% Only the fs=N/5 assumption and 256-sample minimum are replaced with
% explicit fs and a one-second minimum. No C10P/BioMarkPatV2 core is used.
% Original log-covariance values can be NEGATIVE; do not assume f>=0.
% The supplied atlas is copied, not re-learned. Its historical training
% provenance is unknown here; it must not contain held-out-subject tuning.
% Preserve electrode order (including the original 14-channel atlas order).
%
% SHAPES: band phase locates cycles; a local fit to centred broadband EEG
% uses up to 3 harmonics below 0.45*fs. Rise/fall balance and peak/trough
% sharpness therefore need not collapse to narrow-band sinusoid shape.
% Harmonics are contextual waveform descriptors, not proven neural sources.
% Three ternary symbols (rise, sharpness, envelope trend) define 27 codons.
% Codon changes, harmonic residual and period/amplitude changes enter the
% irregularity table. Burst uses continuous band-envelope excess.
% Unsupported harmonic geometry stays zero; gamma shape at low fs and
% sub-Hz delta in a one-second epoch have unavoidable information limits.
% Tied new shape scores never create directed off-diagonal edges.
% New diagonals encode supported local scores, signed scores mapped to [0,1].
% New layers preserve burden; they are not independently L1-normalized.
% Rank direction is statistical order, not a causal connection.
%
% A longer input is summarized as one epoch. Do not concatenate subjects.
% Compare base-only, shape-only and combined inside nested subject-wise CV.
% MATLAB R2018b+. Original filtering uses butter/filtfilt when available,
% otherwise its supplied FFT fallback. New shape filtering uses stable SOS
% sections when available, otherwise the supplied FFT fallback.
% Filter backend must remain consistent across all compared recordings.
% Speed optimization: vectorized tables/phase flow, cached filter designs and
% harmonic grids. Same 25 layers and operator definitions; floating-point
% roundoff may differ. Python timings are reproduced with
% CodonPat_Python_Benchmark.py; MATLAB correctness checks: test_CodonPat.
% Python timing results are not native MATLAB runtime measurements.

narginchk(2,2);
wantDNA = nargout >= 3;
validateattributes(X,{'numeric'},{'real','2d','nonempty','nonsparse'},mfilename,'X');
validateattributes(fs,{'numeric'},{'real','scalar','finite','>',90},mfilename,'fs');
if size(X,1)<size(X,2), X=X.'; end
sinyal=repair_nonfinite_D5(double(X));
Fs=double(fs); epsi=1e-12;
[N,C]=size(sinyal);
if N<ceil(Fs) || C<2
    error('CodonPat:Size','At least one second and two channels are required.');
end
% Shape branch scaling is separate; it never changes the inherited core.
xShape=bsxfun(@minus,sinyal,mean(sinyal,1));
shapeScale=max(abs(xShape(:)));
if isfinite(shapeScale) && shapeScale>0
    xShape=xShape/shapeScale;
else
    xShape=zeros(N,C);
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
    PAT = zeros(C,C,25);
    if wantDNA
        EEGDNA = repmat(struct('rhythm',0,'channel',0,'cycles',[],'rejected',[]),5,C);
    end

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

        % Four additional morphology tables; the base matrix stays intact.
        [S,W,REC] = cp_rhythm_shapes(xShape,Fs,lo,hi,wantDNA);
        if wantDNA
            for c = 1:C
                EEGDNA(r,c) = struct('rhythm',r,'channel',c,'cycles',REC{c}.cycles,'rejected',REC{c}.rejected);
            end
        end
        for shapeID=1:4
            layer=5+(r-1)*4+shapeID;
            PAT(:,:,layer)=cp_shape_table(S(:,:,shapeID),W(:,:,shapeID),shapeID<=2);
        end
    end

    PAT(~isfinite(PAT))=0;
    features=reshape(PAT,1,[]);
    if nargout >= 4
        metadata = cp_metadata(Fs,C,bands,routeMaps);
    end
    if numel(features)~=25*C*C || ~isreal(features) || any(~isfinite(features))
        error('CodonPat:Output','Output must be a finite real 1 x (25*C*C) vector.');
    end
end

function [S,W,REC]=cp_rhythm_shapes(X,fs,lo,hi,wantDNA)
if nargin < 5, wantDNA = false; end
% Shared rhythm branch. Reflection reduces jumps but adds no observations.
[N,C]=size(X);
pad=min(N-1,max(round(fs),round(.25*N)));
XP=[flipud(X(2:pad+1,:));X;flipud(X(end-pad:end-1,:))];
YP=cp_shape_bandpass(XP,fs,lo,hi);
AP=analytic_signal_D5(YP);
Y=YP(pad+(1:N),:); A=abs(AP(pad+(1:N),:));
PH=unwrap(angle(AP(pad+(1:N),:)),[],1);
powBroad=mean(X.^2,1);
support=min(1,max(0,mean(Y.^2,1)./max(powBroad,realmin)));
support(powBroad==0)=0;
S=zeros(N,C,4); W=zeros(N,C,4); REC=cell(1,C);
for c=1:C
    if wantDNA
        [sc,wc,REC{c}]=cp_shapes(X(:,c),Y(:,c),A(:,c),PH(:,c),fs,[lo hi],support(c));
    else
        [sc,wc]=cp_shapes(X(:,c),Y(:,c),A(:,c),PH(:,c),fs,[lo hi],support(c));
    end
    S(:,c,:)=reshape(sc,N,1,4);
    W(:,c,:)=reshape(wc,N,1,4);
end
end

function Y=cp_shape_bandpass(X,fs,lo,hi)
% Stable implementation for added layers; original D5 filtering untouched.
hi=min(hi,.98*(fs/2));
if exist('butter','file')==2 && exist('zp2sos','file')==2 && exist('filtfilt','file')==2
    [sos,g]=cp_cached_filter(fs,lo,hi,true);
    Y=filtfilt(sos,g,X);
else
    Y=fft_bandpass_D5(X,fs,lo,hi);
end
if any(~isfinite(Y(:)))
    error('CodonPat:ShapeFilter','Nonfinite shape filter output. Check input magnitude and fs.');
end
end

function [S,W,rec]=cp_shapes(x,y,a,phi,fs,band,support)
% Cycle geometry on a rhythm-adapted, three-harmonic waveform fit.
% rec (optional): accepted-cycle table and rejected-cycle indicators.
N=numel(y); S=zeros(N,4); W=zeros(N,4);
wantRec = nargout >= 3;
rec = struct('cycles',zeros(0,17),'rejected',zeros(0,4));
if support<1e-8, return; end
% Envelope bursts keep temporal extent and amplitude, not only local rank.
fc=mean(band);
env=movmean(a,max(1,round(.1*fs/fc)));
ref=max(median(env),sqrt(mean(env.^2))*.05);
if ref<=realmin, return; end
if wantRec
    acc=zeros(0,17); rej=zeros(0,4);
end
excess=max(0,env/ref-1);
S(:,3)=excess./(1+excess);
W(:,3)=support*min(1,env/(2*ref));
% Upward zero crossings; only complete observed cycles are considered.
k=find(y(1:end-1)<=0 & y(2:end)>0);
zc=k-y(k)./(y(k+1)-y(k));
% These grids depend only on phase position, never on the EEG or labels.
persistent sinGrid cosGrid
if isempty(sinGrid)
    u=(0:255)'/256; sinGrid=zeros(256,3); cosGrid=zeros(256,3);
    for h=1:3
        sinGrid(:,h)=sin(2*pi*h*u); cosGrid(:,h)=cos(2*pi*h*u);
    end
end
amplitudeFloor=1e-10*max(abs(x));
prevP=NaN; prevCode=NaN; prevAmp=NaN;
for j=1:numel(zc)-1
    left=zc(j); right=zc(j+1); period=right-left;
    f0=fs/period;
    if f0<.75*band(1) || f0>1.25*band(2) || period<2.5
        prevP=NaN; prevCode=NaN; prevAmp=NaN;
        if wantRec, rej(end+1,:)=[j left right 1]; end
        continue;
    end
    ii=ceil(left):min(N,floor(right));
    if numel(ii)<2
        if wantRec, rej(end+1,:)=[j left right 2]; end
        continue;
    end
    % Full morphology requires Nyquist-observed harmonics, not upsampling.
    H=min(3,floor(.45*fs/f0));
    if H<1
        if wantRec, rej(end+1,:)=[j left right 3]; end
        continue;
    end
    local=max(1,floor(left-period)):min(N,ceil(right+period));
    H=min(H,max(1,floor((numel(local)-3)/2)));
    % Phase follows actual band rhythm; anchor to this observed crossing.
    phase0=interp1((1:N).',phi,left,'linear');
    ph=phi(local)-phase0;
    phaseSpan=ph(end)-ph(1);
    if phaseSpan<=pi
        if wantRec, rej(end+1,:)=[j left right 4]; end
        continue;
    end
    tt=((local(:)-mean(local))/max(period,1));
    B=zeros(numel(local),2+2*H); B(:,1)=1; B(:,2)=tt;
    for h=1:H
        B(:,2*h+1)=sin(h*ph); B(:,2*h+2)=cos(h*ph);
    end
    if rank(B)<size(B,2)
        if wantRec, rej(end+1,:)=[j left right 5]; end
        continue;
    end
    coef=B\x(local);
    pred=B*coef;
    err=sum((x(local)-pred).^2)/max(sum((x(local)-mean(x(local))).^2),realmin);
    fitQuality=max(0,1-min(1,err));
    % Dense grid evaluates the fitted curve; it is not extra measured data.
    curve=zeros(256,1);
    for h=1:H
        curve=curve+coef(2*h+1)*sinGrid(:,h)+coef(2*h+2)*cosGrid(:,h);
    end
    amplitude=max(curve)-min(curve);
    if amplitude<amplitudeFloor || fitQuality<.05
        if wantRec, rej(end+1,:)=[j left right 6]; end
        continue;
    end
    [~,ip]=max(curve); [~,it]=min(curve);
    rise=mod(ip-it,256)/256;
    asym=2*rise-1; % negative = fast rise; positive = slow rise.
    % Curvature across 1/16 of the cycle, normalized by peak-to-peak size.
    d=16;
    pminus=mod(ip-1-d,256)+1; pplus=mod(ip-1+d,256)+1;
    tminus=mod(it-1-d,256)+1; tplus=mod(it-1+d,256)+1;
    kp=max(0,2*curve(ip)-curve(pminus)-curve(pplus))/amplitude;
    kt=max(0,curve(tminus)+curve(tplus)-2*curve(it))/amplitude;
    sharp=(kp-kt)/max(kp+kt,realmin);
    % Four bounded, geometrically distinct maps. Preserve sign in rank
    % order; diagonal values map signed geometry into [0,1].
    envTrend=(env(ii(end))-env(ii(1)))/max(mean(env(ii)),realmin);
    code=1+cp_symbol(asym,.10)+3*cp_symbol(sharp,.15)+9*cp_symbol(envTrend,.20);
    fundamental=coef(3)*sinGrid(:,1)+coef(4)*cosGrid(:,1);
    residual=sum((curve-fundamental).^2)/max(sum(curve.^2),realmin);
    drift=0; change=0; ampChange=0;
    if isfinite(prevP)
        drift=abs(log(period/prevP));
        change=double(code~=prevCode);
        ampChange=abs(log(amplitude/prevAmp));
    end
    % Change in codons is explicit; irregularity also has continuous terms.
    irregular=(residual+drift+ampChange+.25*change);
    irregular=irregular/(1+irregular);
    reliability=support*fitQuality*min(1,mean(env(ii))/(2*ref));
    S(ii,1)=asym; S(ii,2)=sharp; S(ii,4)=irregular;
    W(ii,[1 2 4])=reliability;
    % Harmonic geometry is unidentifiable when only a fundamental exists.
    if H<2, S(ii,1:2)=0; W(ii,1:2)=0; end
    if wantRec
        % [cycleIdx start end startTime endTime duration f0 H fitQuality asym sharp envTrend code residual amplitude reliability harmonicSupported]
        acc(end+1,:)=[j left right (left-1)/fs (right-1)/fs period/fs f0 H fitQuality asym sharp envTrend code residual amplitude reliability double(H>=2)];
    end
    prevP=period; prevCode=code; prevAmp=amplitude;
end
if wantRec
    rec.cycles=acc; rec.rejected=rej;
end
end

function v=cp_symbol(x,tol)
v=1;
if x< -tol, v=0; elseif x>tol, v=2; end
end

function T=cp_shape_table(S,W,isSigned)
% Same ranked-neighbour rule, vectorized for rows without active ties.
[N,C]=size(S); T=zeros(C,C);
A=S; A(W<=0)=-Inf;
[values,R]=sort(A,2,'descend');
row=(1:N).';
idx=bsxfun(@plus,row,(R-1)*N);
wr=W(idx);
active=wr(:,1:C-1)>0 & wr(:,2:C)>0;
gap=abs(diff(values,1,2));
tied=any(active & gap<=1e-9,2);
fast=active & ~tied;
i=R(:,1:C-1); j=R(:,2:C);
if any(fast(:))
    weight=sqrt(wr(:,1:C-1).*wr(:,2:C)).*min(1,gap);
    ind=i(fast)+(j(fast)-1)*C;
    T=reshape(accumarray(ind,weight(fast),[C*C 1],@sum,0),C,C);
end
% Preserve the exact original tie-group rule, with block outer products.
for n=find(tied).'
    valid=wr(n,:)>0; ids=R(n,valid); v=values(n,valid);
    boundary=[1 find(abs(diff(v))>1e-9)+1 numel(ids)+1];
    for q=1:numel(boundary)-2
        aa=boundary(q):boundary(q+1)-1;
        bb=boundary(q+1):boundary(q+2)-1;
        ia=ids(aa); ib=ids(bb);
        gapValue=min(1,abs(v(aa(1))-v(bb(1))));
        block=sqrt(W(n,ia).'*W(n,ib))*gapValue/(numel(aa)*numel(bb));
        T(ia,ib)=T(ia,ib)+block;
    end
end
T=T/(N*max(C-1,1));
if isSigned, local=(S+1)/2; else, local=abs(S); end
T(1:C+1:end)=mean(W.*local,1);
end

function [first,second]=cp_cached_filter(fs,lo,hi,useSOS)
% Cache coefficients only; no participant data or fitted parameters stored.
persistent keys firstCache secondCache cacheFs
if isempty(cacheFs) || cacheFs~=fs
    keys=zeros(0,3); firstCache={}; secondCache={}; cacheFs=fs;
end
key=[lo hi double(useSOS)];
hit=find(all(bsxfun(@eq,keys,key),2),1);
if isempty(hit)
    if useSOS
        [z,p,k]=butter(4,[lo hi]/(fs/2),'bandpass');
        [first,second]=zp2sos(z,p,k);
    else
        [first,second]=butter(4,[lo hi]/(fs/2),'bandpass');
    end
    hit=size(keys,1)+1;keys(hit,:)=key;
    firstCache{hit}=first; secondCache{hit}=second;
else
    first=firstCache{hit}; second=secondCache{hit};
end
end

function routeMaps = route_dictionary_D5(nCh)

    routeMaps = zeros(nCh,nCh,5);

    if nCh ~= 14
        % Deterministic topology-only fallback for a different montage.
        % Supplied special atlas is only defined for C=14; no performance is verified here.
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

    rootAmplitude=sqrt(max(amplitudeSupport,0));
    cosineAmplitude=rootAmplitude.*cos(phase);
    sineAmplitude=rootAmplitude.*sin(phase);
    for lagID=1:numel(lags)
        lag=lags(lagID);
        if lag>=nSamples, continue; end
        source=1:nSamples-lag; target=1+lag:nSamples;
        % cos(target-source) = cos(source)*cos(target)+sin(source)*sin(target)
        flow=0.5*(rootAmplitude(source,:).'*rootAmplitude(target,:) + ...
            cosineAmplitude(source,:).'*cosineAmplitude(target,:) + ...
            sineAmplitude(source,:).'*sineAmplitude(target,:));
        Mraw=Mraw+lagWeights(lagID)*max(flow,0);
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
        [b,a] = cp_cached_filter(fs,lo,hi,false);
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

function meta = cp_metadata(fs,C,bands,routeMaps)
% Descriptive metadata of the 4,900-dimensional representation.
names = {'AF3','F7','F3','FC5','T7','P7','O1','O2','P8','T8','FC6','F4','F8','AF4'};
if C ~= 14, names = arrayfun(@(k) sprintf('Ch%d',k),1:C,'UniformOutput',false); end
rh = {'A','B','T','G','D'};
coreOps = {{'PositiveRankFlow','LineLength','LogCovariance','PhaseFlow'}, ...
           {'PositiveRankFlow','LogCovariance(d1)','AbsoluteLagFlow','CompositeBurst'}, ...
           {'LogCovariance(d2)','PositiveRankFlow','CompositeBurst','LogCovariance(d1)'}, ...
           {'AbsoluteLagFlow','LineLength','Power','CompositeBurst'}, ...
           {'LogCovariance','LogCovariance(d1)','LogCovariance(d2)','CompositeBurst'}};
shapes = {'RiseFall','Sharpness','Burst','Irregularity'};
layers = cell(1,25);
for r=1:5
    layers{r} = [rh{r} '-core'];
    for k=1:4, layers{5+(r-1)*4+k} = [rh{r} '-' shapes{k}]; end
end
[s,t,l] = ndgrid(1:C,1:C,1:25);
meta = struct('fs',fs,'channelNames',{names},'rhythms',{rh},'bands',bands, ...
    'layerNames',{layers},'coreOperators',{coreOps},'shapeOperators',{shapes}, ...
    'routeAtlas',routeMaps,'featureSource',s(:)','featureTarget',t(:)','featureLayer',l(:)', ...
    'indexFormula','j = s + C(t-1) + C^2(l-1)', ...
    'thresholds',struct('rise',0.10,'sharpness',0.15,'envelope',0.20,'minFitQuality',0.05, ...
                        'bandTolerance',[0.75 1.25],'maxHarmonics',3,'harmonicNyquistFraction',0.45), ...
    'filterBackend',cp_backend(),'nFeatures',25*C*C);
end

function b = cp_backend()
if exist('butter','file')==2 && exist('zp2sos','file')==2 && exist('filtfilt','file')==2
    b = 'Butterworth order 4, zero-phase (b,a core; SOS shape branch)';
else
    b = 'FFT band mask fallback';
end
end
