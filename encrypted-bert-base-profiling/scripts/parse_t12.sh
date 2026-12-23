# parse helpers, the same as in scripts/common.sh (parse_table3, parse_census); sourced by a100_table12.sh
parse_table3() {
    awk 'BEGIN { OFS="\t"; print "layer","op","n","piece_s","total_s","live_gib","dev_used_gib","hmul","hrot","keysw","relin" }
        /^  bert-step  layer=/ { match($0, /layer=[0-9]+/); L=substr($0, RSTART+6, RLENGTH-6); next }
        /^\[table3\] layer / { next }
        /^\[table3\] / { if ($2=="op" && $3=="n") next; if (L=="") next
                         print L, $2, $3, $4, $5, $6, $7, $8, $9, ($10==""?"NA":$10), ($11==""?"NA":$11) }' "$1"
}
parse_census() {
    awk 'BEGIN { OFS="\t"; print "layer","tag","boots","total_s","per_boot_s" }
        /^  bert-step  layer=/ { match($0, /layer=[0-9]+/); L=substr($0, RSTART+6, RLENGTH-6); next }
        /^\[boot-census\] tag=/ { if (L=="") next; t=$2; b=$3; s=$4; p=$5
            sub(/^tag=/, "", t); sub(/^boots=/, "", b); sub(/^total_s=/, "", s); sub(/^per_boot_s=/, "", p); print L, t, b, s, p }' "$1"
}
