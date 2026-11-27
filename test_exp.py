from config.config import params_config
import pprint 
import json
from pathlib import Path
import langfuse
from langfuse import get_client
from dotenv import load_dotenv
from typing import Literal

load_dotenv()

def flatten_params(params_dict:dict)->dict:
  config_dict={}
  for key,value in params_dict.items():
    if isinstance(value,dict):
      config_dict.update(flatten_params(value))
    else:
      if key in config_dict:
        raise ValueError(f"Duplicate key found:{key}")
      config_dict[key]=value
  return config_dict

flatten_params=flatten_params(params_config.model_dump())
pprint.pprint(flatten_params)


def get_latest_results(path:Path|str):
  filenames=[]

  files=path.glob("*.json")
  for file in files:
    filenames.append(file.stem)

  return max(filenames)
  

ROOT_DIR=Path(__file__).parent 
evaluation_result_dir=ROOT_DIR/"reports"/"evaluation_results"

recent_file=get_latest_results(evaluation_result_dir)
print(recent_file)

def get_metrics_from_results(results_json)->dict:
  metrics={}
  with open(results_json,'r') as file:
    metrics_results=json.load(file)["metricsScores"]

    for result in metrics_results:
      metric_name=result['metric'].removesuffix("[GEval]") if "[GEval]" in result['metric'] else result['metric'].strip()
      scores=result['scores']
      avg_score=round(sum(scores)/len(scores),2)

      metrics[metric_name]=avg_score

  return metrics

filename=(evaluation_result_dir/get_latest_results(evaluation_result_dir)).as_posix()+".json"

print(get_metrics_from_results(filename))

def import_system_prompt(label="staging")->str:
  langfuse=get_client()
  prompt=langfuse.get_prompt(
    name="rag_app_system_prompt",
    type="text",
    label=label
  )

  return prompt.prompt

prompt=import_system_prompt(params_config.rag_app.prompt_label)
print(prompt)

def artifact_name(artifact_type:Literal["eval_dataset","golden_dataset"],artifact_dir:str)->tuple[str,str]:
  DATA_PATH=ROOT_DIR/"data"/"evaluation"
  if artifact_type=="eval_dataset":
    artifact_path=(DATA_PATH/"eval_dataset"/params_config.evaluation_dataset.evaluation_dataset_filename).as_posix()+".json"
    return {artifact_path,artifact_dir}

  elif artifact_type=="golden_dataset":
    artifact_path=(DATA_PATH/"goldens"/params_config.golden_dataset.golden_dataset_filename).as_posix()+".json"
    return {artifact_path,artifact_dir}

print(artifact_name(artifact_type="eval_dataset",artifact_dir="naman"))

def return_code_files():
  code_file_paths=ROOT_DIR/"src"
  app_code_path=code_file_paths/"app"/"rag_workflow_new.py"
  eval_data_path=code_file_paths/"data"/"generate_eval_dataset.py"
  golden_data_path=code_file_paths/"data"/"generate_goldens_new.py"
  evaluation_path=code_file_paths/"evals"/"application_evals"/"evaluate_rag_app.py"

  return [file.as_posix() for file in [app_code_path,eval_data_path,golden_data_path,evaluation_path]]

print(return_code_files())