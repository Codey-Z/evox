clc
clear all
datalist = {'9_Tumors','11_Tumors','Adenocarcinoma','ALLAML','Brain_Tumor1','Brain_Tumor2','DLBCL','Leukemia1',...
            'Leukemia2','Leukemia_3','Lung_Cancer','Lymphoma','nci9','Nci','orlraws10P','Prostate6033',...
            'Prostate_Tumor','SRBCT','TOX_171'};
seedindex = cell(1,19);
for num = 1:numel(datalist)
    
    dataName = datalist(num);
    dataName = cell2mat(datalist(num));
    dataPath = 'data/';
    dataPath = fullfile(dataPath,datalist{num});
    load(dataPath);
    numSamples  = size(X,1);
    shuffledIndices = randperm(numSamples);
    seedindex{num} = shuffledIndices;
    
end
save('seedindex.mat', 'seedindex');