# 数据接口

出于隐私和公开发布要求，作品集不包含原始喉镜图像、患者信息或教师输出。准备数据时，把四分类清单保存为 `data/splits_4class.csv`，图片路径应指向你本地的受控数据目录。

必需列：

```text
sample_id,source_index,label_id,label_name,location,image_path,image_description,split
```

`label_id` 只能是 `1`–`4`，`split` 只能是 `train`、`val`、`test`。图像描述应由图像到文本模型离线生成，且只记录可观察表现，不包含诊断结论。运行前可执行：

```bash
python3 scripts/validate_manifest.py data/splits_4class.csv
```

教师 JSONL 仅应放在本地受控环境，所需字段见 `prompts/teacher_language_user.txt` 和 `src/bert_exp/train.py`。
