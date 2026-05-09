echo "User case 1: Online score with overrides"
echo

curl -X POST "http://localhost:8000/score/online" \
  -H "Content-Type: application/json" \
  -d '{"player_id": "203458", "override_features": {"avg_salary": 30.0}}'

echo
echo "User case 2: Batch scoring"
echo

curl -X POST "http://localhost:8000/score/batch" \
  -H "Content-Type: application/json" \
  -d '{"player_ids": ["203458", "201143", "1630578"]}'

echo
echo "User case 3: Historical snapshot"
echo

curl -X POST "http://localhost:8000/score/batch/historical" \
  -H "Content-Type: application/json" \
  -d '{"player_ids": ["203458", "203952"], "as_of_date": "2023-06-01"}'

echo
