import json, pathlib, sys, unittest
w=pathlib.Path('/tmp/manip098_fix_workspace')
script=w/'project/captures/thesis/manip_100test/script'
sys.path.insert(0,str(script))
paths=json.loads((w/'paths.json').read_text());audit=pathlib.Path(paths['audit'])
expected={
 'test_experiment_diagnostics.Diagnostics.test_tracker_all_original_code_identical_except_save_calls',
 'test_retry_capture.CaptureImplementation.test_capture_and_recognition_operations_unchanged',
}
suite=unittest.defaultTestLoader.discover(str(script),pattern='test*.py')
with (audit/'tests_full.log').open('w') as stream:
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
failures=[test.id() for test,_ in result.failures]
errors=[test.id() for test,_ in result.errors]
payload={'tests_run':result.testsRun,'passed':result.testsRun-len(failures)-len(errors)-len(result.skipped),
 'failures':failures,'errors':errors,'skipped':[t.id() for t,_ in result.skipped],
 'preexisting_failures':sorted(set(failures)&expected),
 'unexpected_failures':sorted((set(failures)-expected)|set(errors)),
 'baseline_confirmation_log':'baseline_two_tests.log','new_gap_tests':9,
 'hardware_actions':False,'note':'The two source-equivalence tests also fail before these changes. Their recognition/tracking sources were not modified.'}
(audit/'test_results.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(payload,ensure_ascii=False))
sys.exit(bool(payload['unexpected_failures']) or len(payload['preexisting_failures'])!=2)
