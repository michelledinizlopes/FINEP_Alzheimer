#!/bin/bash

# Parse command-line arguments
while [[ $# -gt 0 ]]; do
    key="$1"
    case $key in
        --subject_dir)
        subject_dir="$2"
        shift
        shift
        ;;
        --output_dir)
        output_dir="$2"
        shift
        shift
        ;;
        --fs_license_dir)
        fs_license_dir="$2"
        shift
        shift
        ;;
        --fs_license_name)
        fs_license_name="$2"
        shift
        shift
        ;;
        --t1w_file)
        t1w_file="$2"
        shift
        shift
        ;;
        --subject_id)
        subject_id="$2"
        shift
        shift
        ;;
        *)    # unknown option
        shift
        ;;
    esac
done

#Inside of the container
docker run --gpus all -v "$subject_dir":/data \
                      -v "$output_dir":/output \
                      -v "$fs_license_dir":/fs_license \
                      --rm --user "$(id -u):$(id -g)" deepmi/fastsurfer:latest \
                      --fs_license "/fs_license/$fs_license_name" \
                      --t1 "/data/$t1w_file" \
                      --sid "$subject_id" --sd /output \
                      --parallel \
                      --seg_only --py python3 \
                      --allow_root \
                      --device "cuda"
