from pathlib import Path
import json, time, zipfile
from mango_flow70_runner import batch_run
root=Path('HydroBots/experiments/flow70_v9'); weights=Path('HydroBots/experiments/potato_v9/selected_bottle_mango_v9.pt'); temporary=Path.home()
while True:
 completed=len(list(root.glob('Sequence_*/summary.json')))
 if completed==70:
  print('FLOW70_V9_COMPLETE',flush=True); break
 for batch in sorted(Path('.').glob('flow_v9_batch*.zip')):
  try:
   with zipfile.ZipFile(batch) as archive:
    items=json.loads(archive.read('batch_manifest.json'))['items']; assert items and archive.testzip() is None
  except (ValueError, OSError, KeyError, zipfile.BadZipFile, AssertionError): continue
  print('PROCESSING',batch.name,flush=True); batch_run(weights,batch,root,'0',temporary); batch.unlink(); print('FINISHED',batch.name,flush=True)
 time.sleep(3)
