#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"
compose=(docker compose -f docker-compose.dev.yml)
if [[ ${1:-} == --default ]]; then
  compose=(docker compose -f docker-compose.yml)
  shift
  suffix=""
else
  suffix="_dev"
  if [[ ${1:-} == --cpu ]]; then
    compose+=(-f docker-compose.dev.cpu.yml)
    shift
  fi
fi

usage() {
  echo "Usage: $0 [--default|--cpu] [api|taxon_worker|identification_worker]" >&2
  exit 1
}

if [[ $# == 0 ]]; then
  exec "${compose[@]}" up -d --no-build --pull never
fi
[[ $# == 1 ]] || usage

# Each image has one build target, but may be used by multiple services.
case "$1" in
  api) services=("api$suffix" "operations_monitor$suffix") ;;
  taxon_worker) services=("taxon_worker$suffix" "duplicate_worker$suffix") ;;
  identification_worker) services=("identification_worker$suffix") ;;
  *) usage ;;
esac

"${compose[@]}" build "$1$suffix"
exec "${compose[@]}" up -d --no-deps --no-build --pull never --force-recreate "${services[@]}"
