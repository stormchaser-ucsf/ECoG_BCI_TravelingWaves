function filename = run_preprocess_code_B1(zthresh,folders,working_dir,root_path,d2,ecog_grid,...
    grid_layout,elecmatrix,bpFilt,d1)

hilbert_flag=1;
xol_days=[];
xcl_days=[];
stats_ol_days={};
stats_cl_days={};
stats_ol_hg_days={};
stats_cl_hg_days={};
wave_plv_ol_days={};
nonwave_plv_ol_days={};
wave_plv_cl_days={};
nonwave_plv_cl_days={};

if zthresh==0.5
    filename = 'B1_waves_Arrow_stability_hgFilterBank_PLV_AccStatsCL_v2_WaveZThresh_pt5_new.mat';
elseif zthresh==1
    filename = 'B1_waves_Arrow_stability_hgFilterBank_PLV_AccStatsCL_v2_WaveZThresh_1_new.mat';
elseif zthresh==0
    filename = 'B1_waves_Arrow_stability_hgFilterBank_PLV_AccStatsCL_v2_WaveZThresh_0_new.mat';
end

filename = fullfile(working_dir,filename)

for days=1:length(folders)-1 %if B1-> it is -1
    disp(['Processing day ' num2str(days)])
    folderpath = fullfile(root_path,folders{days},'Robot3DArrow');    
    D= dir(folderpath);
    D = D(3:end);
    imag_idx=[];
    online_idx=[];
    for j=1:length(D)
        subfoldername = dir(fullfile(folderpath,D(j).name));
        if length(subfoldername)>2
            if strcmp(subfoldername(3).name,'Imagined')
                imag_idx=[imag_idx j];
            elseif strcmp(subfoldername(3).name,'BCI_Fixed')
                online_idx=[online_idx j];
            end
        end
    end

    %%%%%% get imagined data files    
    stats_ol=[];stats_ol_hg=[];
    stats_ol_days{days}=stats_ol;
    stats_ol_hg_days{days} = stats_ol_hg;

    %%%%%% get online data files %%%%%
    files=[];
    for ii=1:length(online_idx)
        imag_folderpath = fullfile(folderpath, D(online_idx(ii)).name,'BCI_Fixed');
        files = [files;findfiles('mat',imag_folderpath)'];
    end

    idx=1:length(files);
    [stats_cl,stats_cl_hg] = planar_waves_stats(files(idx),d2,hilbert_flag,ecog_grid,...
        grid_layout,elecmatrix,bpFilt,d1,1,zthresh);
    stats_cl_days{days}=stats_cl;
    stats_cl_hg_days{days}=stats_cl_hg;

    save(filename,'-v7.3')

end
