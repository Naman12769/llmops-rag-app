import inspect
import deepeval
# dataset = deepeval.dataset.dataset.EvaluationDataset()
from deepeval.dataset.dataset import EvaluationDataset
from langfuse import get_client

# get_client()

dataset = EvaluationDataset()

print("DeepEval version:", deepeval.__version__)

# print(inspect.signature(dataset.save_as))

print(inspect.getsource(dataset.save_as))


def import_system_prompt(label="staging")->str:
  langfuse=get_client()
  prompt=langfuse.get_prompt(
    name="rag_app_system_prompt",
    type="text",
    label=label
  )

  return prompt.prompt

# def artifact_name(artifact_type:Literal["eval_dataset","golden_dataset"],artifact_dir:str)->tuple[str,str]:
#   DATA_PATH=ROOT_DIR/"data"/"evaluation"
#   if artifact_type=="eval_dataset":
#     artifact_path=(DATA_PATH/"eval_dataset"/params_config.evaluation_dataset.evaluation_dataset_filename).as_posix()+".json"
#     return {artifact_path,artifact_dir}

#   elif artifact_type=="golden_dataset":
#     artifact_path=(DATA_PATH/"goldens"/params_config.golden_dataset.golden_dataset_filename).as_posix()+".json"
#     return {artifact_path,artifact_dir}


# def return_code_files():
#   code_file_paths=ROOT_DIR/"src"
#   app_code_path=code_file_paths/"app"/"rag_workflow_new.py"
#   eval_data_path=code_file_paths/"data"/"generate_eval_dataset.py"
#   golden_data_path=code_file_paths/"data"/"generate_goldens_new.py"
#   evaluation_path=code_file_paths/"evals"/"application_evals"/"evaluate_rag_app.py"

#   return [file.as_posix() for file in [app_code_path,eval_data_path,golden_data_path,evaluation_path]]