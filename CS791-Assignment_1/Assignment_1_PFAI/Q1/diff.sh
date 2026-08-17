#!/bin/bash

# Check if exactly 2 arguments are passed
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 file1.txt file2.txt"
    exit 1
fi

file1=$1
file2=$2

# Check if files exist
if [ ! -f "$file1" ]; then
    echo "Error: $file1 not found!"
    exit 1
fi

if [ ! -f "$file2" ]; then
    echo "Error: $file2 not found!"
    exit 1
fi

# Run diff
echo "Differences between $file1 and $file2:"
diff -u "$file1" "$file2"
