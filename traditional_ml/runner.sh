model=("gbdt" "adaboost" "rf")
task_name=("gby" "value" "agg")

for i in "${!model[@]}";
do
  for j in "${!task_name[@]}";
  do
    python metadata_train.py --file_dir "/storage1/" --model_name ${model[$i]} --task_name ${task_name[$j]} --model_types "pivotTable" --model_dir "model"
  done
done
