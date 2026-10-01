#!/usr/bin/env bash
# Dependency enumeration framework; no unreviewed remote asset is downloaded.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
LIST="$ROOT/simulation/hospital/fuel_models.txt"
case "${1:---list}" in
  --list|--dry-run)
    while IFS= read -r model; do
      [[ -z "$model" || "$model" == \#* ]] && continue
      printf '%s\t%s\n' "$model" "https://fuel.ignitionrobotics.org/1.0/OpenRobotics/models/$model"
    done < "$LIST"
    ;;
  --help)
    printf 'Usage: %s [--list|--dry-run|--fetch]\n' "$0"
    printf 'Lists hospital.world dependencies. Fetch requires reviewed model revisions/licenses.\n'
    ;;
  --fetch)
    printf 'BLOCKED: per-model revisions, licenses and download verification are not configured. No download attempted.\n' >&2
    exit 3
    ;;
  *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
esac
