#!/bin/bash


get_utc_datetime() {
  utc_datetime=$(date -u +"%Y-%m-%d_%H-%M-%S")
  echo "$utc_datetime"
}

#User inputs:
bids_root_dir=$HOME/gitworkspace/ENACOM/FINEP/DATASETS/dataset_oasis3_selected/sub-OAS30899/ses-d1616
logs_root_dir=$HOME/gitworkspace/ENACOM/FINEP/logs
export FS_LICENSE=$HOME/gitworkspace/ENACOM/FINEP/fMRIPrep/license.txt
subj=OAS30899
nthreads=8
mem=16 #gb


#Begin:

#Sets logs dir to store logs.log file
datetime=$(get_utc_datetime)
logs_dir=$logs_root_dir/logs_$datetime

#Convert virtual memory from gb to mb
mem=`echo "${mem//[!0-9]/}"` #remove gb at end
mem_mb=`echo $(((mem*1000)-5000))` #reduce some memory for buffer space during pre-processing


#Make fMRIPrep directory and participant directory in derivatives folder
if [ ! -d $bids_root_dir/derivatives/fMRIPrep ]; then
	mkdir $bids_root_dir/derivatives/fMRIPrep
fi

#Creates subject output directory
if [ ! -d $bids_root_dir/derivatives/fMRIPrep/sub-${subj} ]; then
	mkdir $bids_root_dir/derivatives/fMRIPrep/sub-${subj}
fi

#Creates logs root directory if it does not exist
if [ ! -d $logs_root_dir ]; then
	mkdir $logs_root_dir
fi

mkdir $logs_dir

#Copy license inside data directory
if [ ! -f $bids_root_dir/license.txt ]; then
	echo ""
	echo "Copying license.txt to data directory"
	echo ""
	cp $FS_LICENSE $bids_root_dir
fi

#Creates logs.log file inside `logs_dir`
touch $logs_dir/logs.log

docker run -it --rm --name fmriprep_container \
	-v $bids_root_dir:/data:ro \
	-v $bids_root_dir/derivatives/fMRIPrep/sub-${subj}:/out \
	-v $HOME/tmp/fMRIPrep/workdir:/work \
	\
	nipreps/fmriprep:23.0.2 \
	/data /out/fmriprep-23.0.2 \
	participant \
	-w /work \
	--skip-bids-validation \
	--fs-no-reconall \
	--fs-license-file /data/license.txt \
	--anat-only \
	--mem_mb $mem_mb \
	--nthreads $nthreads \
	&>> $logs_dir/logs.log

# Aguarda a finalização do container
#docker wait fmriprep_container &>/dev/null

# Verifica se o container foi finalizado normalmente ou com erro
#exit_code=$(docker inspect -f '{{.State.ExitCode}}' fmriprep_container)
#if [ "$exit_code" -eq 0 ]; then
#  echo "Execução concluída com sucesso."
#else
#  echo "Execução finalizada com erro. Código de saída: $exit_code"
#fi

# Remove o container do Docker
#docker rm fmriprep_container &>/dev/null

#	| tee $logs_dir/logs.txt
#	--participant-label $subj \
#	-v $logs_dir:/logs \

# Save Docker logs to logs.txt
#docker logs $(docker ps -lq) > $logs_dir/logs.txt
