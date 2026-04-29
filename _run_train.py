import subprocess
result = subprocess.run(['python', 'train_model.py'], capture_output=True, text=True, cwd=r'f:\CNNBiGRURelTransE')
with open(r'f:\CNNBiGRURelTransE\_train_output.txt', 'w', encoding='utf-8') as f:
    f.write("=== STDOUT ===\n")
    f.write(result.stdout[-5000:] if len(result.stdout) > 5000 else result.stdout)
    f.write("\n=== STDERR ===\n")
    f.write(result.stderr[-3000:] if len(result.stderr) > 3000 else result.stderr)
print("Done")
