function osc_clus = get_osc_clus(files,bad_ch)



% detecting 1/f stats
osc_clus=[];
stats=[];
pow_freq=[];
ffreq=[];
for ii=1:length(files)
    %disp(ii/length(files)*100)
    loaded=true;
    try
        load(files{ii})
    catch
        loaded=false;
    end
    hand=true;
    if loaded && hand
        data_trial = (TrialData.BroadbandData');

        % run power spectrum and 1/f stats on a single trial basis
        task_state = TrialData.TaskState;

        % kinax = [find(task_state==1) find(task_state==2)];
        % kinax=kinax(1:7);

        kinax = [find(task_state==3)];

        data = cell2mat(data_trial(kinax));

        %data=data(:,elec_list);
        spectral_peaks=[];
        stats_tmp=[];
        parfor i=1:size(data,2)
            x = data(:,i);
            if length(x)>=1024
                [Pxx,F] = pwelch(x,1024,512,1024,1e3);
                %[Pxx,F] = pwelch(x,hamming(1000),500,2048,1000);
                pow_freq = [pow_freq;Pxx' ];
                ffreq = [ffreq ;F'];
                idx = logical((F>0) .* (F<=40));
                F1=F(idx);
                F1=log2(F1);
                power_spect = Pxx(idx);
                power_spect = log2(power_spect);
                tb=fitlm(F1,power_spect,'RobustOpts','on');
                stats_tmp = [stats_tmp tb.Coefficients.pValue(2)];
                bhat = tb.Coefficients.Estimate;
                x = [ones(length(F1),1) F1];
                yhat = x*bhat;
                % get peaks in power spectrum at specific frequencies
                power_spect = zscore(power_spect - yhat);
                [aa ,bb]=findpeaks(power_spect);
                peak_loc = bb(find(power_spect(bb)>1));
                freqs = 2.^F1(peak_loc);
                pow = power_spect(peak_loc);
                %store
                spectral_peaks(i).freqs = freqs;
                spectral_peaks(i).pow = pow;
            end
        end

        % getting oscillation clusters
        if ~isempty(spectral_peaks)
            osc_clus_tmp=[];
            for f=2:40
                ff = [f-1 f+1];
                tmp=0;ch_tmp=[];
                for j=1:length(spectral_peaks)
                    if sum(j==bad_ch)==0
                        freqs = spectral_peaks(j).freqs;
                        for k=1:length(freqs)
                            if ff(1) <= freqs(k)  && freqs(k) <= ff(2)
                                tmp=tmp+1;
                                ch_tmp = [ch_tmp j];
                            end
                        end
                    end
                end
                osc_clus_tmp = [osc_clus_tmp tmp];
            end
            osc_clus = [osc_clus;osc_clus_tmp];
        end
    end   
end
