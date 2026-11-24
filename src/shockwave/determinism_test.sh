#!/bin/bash

# Configuration
LINES_TO_CHECK=1000

# Build with release preset
# cmake --preset release
cmake --build build

# Store the first run's output as reference, filtering out the randomness line
run_test() {
    extra_flags=$1

    build/cu-zksnark --debug $extra_flags test "Spark eval proof" \
        | head -n $LINES_TO_CHECK \
        | grep -v "Randomness seeded to:" \
        | sed -E 's/\[[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}\] //g'
}

reference_output=$(run_test)
counter=1

echo "Reference output (Run #1):"
echo "$reference_output"
echo "-------------------------"

while true; do
    counter=$((counter + 1))
    current_output=$(run_test --cuda)
    
    # Compare current output with reference
    if [ "$current_output" != "$reference_output" ]; then
        echo "Found difference on run #$counter!"
        echo "-------------------------"
        
        # Create temporary files for diff
        echo "$reference_output" > /tmp/ref_output.txt
        echo "$current_output" > /tmp/current_output.txt
        
        # Show unified diff
        echo "Diff (- reference, + current):"
        diff -u /tmp/ref_output.txt /tmp/current_output.txt
        
        # Cleanup
        rm /tmp/ref_output.txt /tmp/current_output.txt
        exit 0
    fi
    
    # Print progress every 10 runs
    if [ $((counter % 10)) -eq 0 ]; then
        echo "Completed $counter runs - no differences found yet..."
    fi
done

