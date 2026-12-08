# Backward-compatible completion wrapper: delegates to scripts/teleopctl_completion.bash
# Usage: source scripts/teleopctl_completion.bash  (or: eval "$(teleopctl completion)")
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/teleopctl_completion.bash"
